"""Read-only AppleSMC thermals and IOReport GPU telemetry for the miner."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import math
import struct
import subprocess
import sys

# M1 thermal-zone mapping: https://github.com/exelban/stats/blob/fc3033afe6ea9e746048c7d903c325db78772136/Modules/Sensors/values.swift#L423-L438
CPU_KEYS = ("Tp09", "Tp0T", "Tp01", "Tp05", "Tp0D", "Tp0H", "Tp0L", "Tp0P", "Tp0X", "Tp0b")
GPU_KEYS = ("Tg05", "Tg0D", "Tg0L", "Tg0T")
GPU_CLEAR = "No throttle reported"


@dataclass(frozen=True)
class Thermals:
    cpu_c: float | None = None
    gpu_c: float | None = None
    fan_percent: float | None = None
    throttle: str | None = None


class _KeyInfo(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("kind", ct.c_uint32), ("attributes", ct.c_uint8)]


class _Message(ct.Structure):
    # Native AppleSMC key-data ABI. Version and power-limit fields are unused for reads.
    _fields_ = [("key", ct.c_uint32), ("reserved", ct.c_uint8 * 24), ("info", _KeyInfo),
                ("result", ct.c_uint8), ("status", ct.c_uint8), ("command", ct.c_uint8),
                ("index", ct.c_uint32), ("data", ct.c_uint8 * 32)]


@lru_cache(maxsize=1)
def _iokit():
    lib = ct.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    port = ct.c_uint32
    signatures = {
        "IOServiceMatching": (ct.c_void_p, [ct.c_char_p]),
        "IOServiceGetMatchingService": (port, [port, ct.c_void_p]),
        "IOServiceOpen": (ct.c_int, [port, port, ct.c_uint32, ct.POINTER(port)]),
        "IOObjectRelease": (ct.c_int, [port]),
        "IOServiceClose": (ct.c_int, [port]),
        "IOConnectCallStructMethod": (ct.c_int, [port, ct.c_uint32, ct.POINTER(_Message), ct.c_size_t,
                                                  ct.POINTER(_Message), ct.POINTER(ct.c_size_t)]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib


def _number(kind, data):
    if kind == b"flt " and len(data) == 4:
        value, = struct.unpack("<f", data)
        return value if math.isfinite(value) else None
    if kind == b"ui8 " and len(data) == 1:
        return data[0]
    if kind == b"fpe2" and len(data) == 2:
        return int.from_bytes(data, "big") / 4
    if kind == b"sp78" and len(data) == 2:
        return int.from_bytes(data, "big", signed=True) / 256
    return None


@contextmanager
def smc_reader():
    lib = _iokit()
    task = ct.c_uint32.in_dll(ct.CDLL(None), "mach_task_self_").value
    matching = lib.IOServiceMatching(b"AppleSMC")
    service = lib.IOServiceGetMatchingService(0, matching) if matching else 0
    if not service:
        raise OSError("AppleSMC service unavailable")
    connection = ct.c_uint32()
    try:
        code = lib.IOServiceOpen(service, task, 0, ct.byref(connection))
    finally:
        lib.IOObjectRelease(service)
    if code:
        raise OSError("AppleSMC connection unavailable")

    def call(request):
        response = _Message()
        size = ct.c_size_t(ct.sizeof(response))
        code = lib.IOConnectCallStructMethod(connection, 2, ct.byref(request), ct.sizeof(request),
                                             ct.byref(response), ct.byref(size))
        if code == 0 and size.value == ct.sizeof(response) and response.result == 0:
            return response
        return None

    def read(key):
        request = _Message(key=int.from_bytes(key.encode("ascii"), "big"), command=9)  # key info
        info = call(request)
        if info is None or not 0 < info.info.size <= 32:
            return None
        request.command = 5  # read bytes
        request.info.size = info.info.size
        reading = call(request)
        if reading is None:
            return None
        return _number(info.info.kind.to_bytes(4, "big"), bytes(reading.data[:info.info.size]))

    try:
        yield read
    finally:
        lib.IOServiceClose(connection)


def _sample(read, m1):
    def hottest(keys):
        values = (read(key) for key in keys)
        return max((v for v in values if v is not None and 0 < v <= 125), default=None)

    count = read("FNum")
    speeds = []
    if count is not None and 0 <= count <= 10 and int(count) == count:
        for i in range(int(count)):
            actual, maximum = read(f"F{i}Ac"), read(f"F{i}Mx")
            if actual is not None and actual >= 0 and maximum is not None and maximum > 0:
                speeds.append(min(100, 100 * actual / maximum))
    return Thermals(hottest(CPU_KEYS) if m1 else None, hottest(GPU_KEYS) if m1 else None,
                    max(speeds, default=None))


@lru_cache(maxsize=1)
def _m1_chip():
    try:
        brand = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                        stderr=subprocess.DEVNULL, text=True, timeout=1).split()
    except (OSError, subprocess.SubprocessError):
        return False
    return brand[:2] == ["Apple", "M1"]


def read_thermals():
    if sys.platform == "darwin":
        try:
            with smc_reader() as read:
                return _sample(read, _m1_chip())
        except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
            pass
    return Thermals()


def _gpu_joules(value, unit):
    scale = {"nJ": 1e9, "uJ": 1e6, "µJ": 1e6, "mJ": 1e3, "J": 1}.get(unit)
    return value / scale if scale and value >= 0 else None


def gpu_energy_reader():
    """Subscribe once to the optional, device-wide IOReport energy counter."""
    return _gpu_reader(b"Energy Model")


def gpu_throttle_reader():
    return _gpu_reader(b"GPU Stats")


def _gpu_changes(previous, current):
    """Compare cumulative event counts and state residencies, never their magnitudes."""
    if not previous or not current or previous.keys() != current.keys():
        return None
    changed = set()
    for key, value in current.items():
        if not 0 <= previous[key] <= value:
            return None
        if value > previous[key]:
            changed.add(key)
    return changed


def _cltm_active(changed):
    return ("PWRCTRL", "CLTMLIMI") in changed or any(
        channel == "GPU_CLTM" and code.startswith("P") and code[1:].isdigit()
        for channel, code in changed)


def gpu_throttle_status(previous, current):
    changed = _gpu_changes(previous, current)
    if not changed:
        return None
    return _gpu_status(changed, current)


def _gpu_status(changed, current):
    reasons = sorted(code for channel, code in changed
                     if (channel == "Throttle" and code != "Total")
                     or (channel == "PMU_RC" and code not in ("NONE", "INVALID")))
    if reasons or ("Throttle", "Total") in changed:
        return "Throttled · " + (", ".join(reasons) or "reason unknown")

    # Controller residency provides context even when no hardware event fired.
    if _cltm_active(changed):
        return "Thermal control (CLTM)"
    if ("PWRCTRL", "PPMLIMIT") in changed:
        return "Power limit (PPM)"
    if ("PWRCTRL", "PRFLIMIT") in changed:
        return "Performance limit (PRFLIMIT)"
    # A flat event counter alone cannot distinguish a quiet GPU from a stale read.
    if (("Throttle", "Total") in current and ("PMU_RC", "NONE") in changed
            and ("PMU_RC", "INVALID") not in changed):
        return GPU_CLEAR
    return None


@dataclass
class ThermalHelpers:
    """Require consecutive CLTM intervals to shed load and a longer quiet run to restore it."""
    limit: int = 6
    hot: int = 0
    quiet: int = 0

    def update(self, previous, current):
        changed = _gpu_changes(previous, current)
        if not changed or not (_cltm_active(changed) or ("GPU_CLTM", "NO_CLTM") in changed):
            self.hot = self.quiet = 0
            return None
        active = _cltm_active(changed)
        clear = not active and _gpu_status(changed, current) == GPU_CLEAR
        self.hot = self.hot + 1 if active else 0
        self.quiet = self.quiet + 1 if clear else 0
        if self.hot >= 2:
            self.limit = max(0, self.limit - 2)
            self.hot = 0
        elif self.quiet >= 5:
            self.limit = min(6, self.limit + 2)
            self.quiet = 0
        return self.limit


@contextmanager
def _gpu_reader(group):
    with ExitStack() as resources:
        try:
            reader = _subscribe_gpu(resources, group) if sys.platform == "darwin" else None
        except (AttributeError, OSError):
            reader = None
        yield reader


def _subscribe_gpu(resources, group_name):
    cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    io = ct.CDLL("/usr/lib/libIOReport.dylib")
    ptr, index = ct.c_void_p, ct.c_long
    utf8 = 0x08000100

    def bind(lib, name, result, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
        return fn

    release = bind(cf, "CFRelease", None, ptr)
    string = bind(cf, "CFStringCreateWithCString", ptr, ptr, ct.c_char_p, ct.c_uint32)
    copy_text = bind(cf, "CFStringGetCString", ct.c_bool, ptr, ptr, index, ct.c_uint32)
    mutable = bind(cf, "CFDictionaryCreateMutableCopy", ptr, ptr, index, ptr)
    get = bind(cf, "CFDictionaryGetValue", ptr, ptr, ptr)
    count = bind(cf, "CFArrayGetCount", index, ptr)
    item = bind(cf, "CFArrayGetValueAtIndex", ptr, ptr, index)
    channels = bind(io, "IOReportCopyChannelsInGroup", ptr, ptr, ptr, index, index, index)
    subscribe = bind(io, "IOReportCreateSubscription", ptr, ptr, ptr, ct.POINTER(ptr), index, ptr)
    sample = bind(io, "IOReportCreateSamples", ptr, ptr, ptr, ptr)
    name = bind(io, "IOReportChannelGetChannelName", ptr, ptr)
    unit = bind(io, "IOReportChannelGetUnitLabel", ptr, ptr)
    value = bind(io, "IOReportSimpleGetIntegerValue", ct.c_int64, ptr, ct.c_int)

    def own(obj):
        if not obj:
            raise OSError("GPU telemetry unavailable")
        resources.callback(release, obj)
        return obj

    def text(obj):
        buf = ct.create_string_buffer(128)
        if obj and copy_text(obj, buf, len(buf), utf8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    group = own(string(None, group_name, utf8))
    key = own(string(None, b"IOReportChannels", utf8))
    source = own(channels(group, None, 0, 0, 0))
    selected = own(mutable(None, 0, source))
    subscribed = ptr()
    subscription = own(subscribe(None, selected, ct.byref(subscribed), 0, None))
    if subscribed.value:
        own(subscribed)

    if group_name == b"GPU Stats":
        subgroup = bind(io, "IOReportChannelGetSubGroup", ptr, ptr)
        state_count = bind(io, "IOReportStateGetCount", ct.c_int, ptr)
        state_name = bind(io, "IOReportStateGetNameForIndex", ptr, ptr, ct.c_int)
        residency = bind(io, "IOReportStateGetResidency", ct.c_int64, ptr, ct.c_int)

    def throttle_counters(array):
        states = {"PMU_RC": "PMU Loop Lost Performance Reason Code States",
                  "GPU_CLTM": "CLTM-induced GPU Performance States",
                  "PWRCTRL": "GPU Power Controller States"}
        counters = {}
        for i in range(count(array)):
            channel = item(array, i)
            if not channel:
                continue
            label = text(name(channel)).strip()
            if label.startswith("Throttle Counter ") and text(subgroup(channel)) == "GPU Throttler Counters":
                key = ("Throttle", label[len("Throttle Counter "):].strip())
                if not key[1] or key in counters:
                    return None
                counters[key] = value(channel, 0)
            elif label in states and text(subgroup(channel)) == states[label]:
                size = state_count(channel)
                if not 0 < size <= 128:
                    return None
                for j in range(size):
                    key = (label, text(state_name(channel, j)).strip())
                    if not key[1] or key in counters:
                        return None
                    counters[key] = residency(channel, j)
        return counters

    def read():
        data = sample(subscription, selected, None)
        if not data:
            return None
        try:
            array = get(data, key)
            if not array:
                return None
            if group_name == b"GPU Stats":
                return throttle_counters(array)
            total = None
            for i in range(count(array)):
                channel = item(array, i)
                if channel and text(name(channel)) == "GPU Energy":
                    if total is not None:
                        return None
                    total = _gpu_joules(value(channel, 0), text(unit(channel)))
                    if total is None:
                        return None
            return total
        finally:
            release(data)

    return read
