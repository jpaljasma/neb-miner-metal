"""Read-only AppleSMC thermals and IOReport GPU energy for the dashboard."""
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


@dataclass(frozen=True)
class Thermals:
    cpu_c: float | None = None
    gpu_c: float | None = None
    fan_percent: float | None = None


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


@contextmanager
def gpu_energy_reader():
    """Subscribe once to the optional, device-wide IOReport energy counter."""
    with ExitStack() as resources:
        try:
            reader = _subscribe_gpu(resources) if sys.platform == "darwin" else None
        except (AttributeError, OSError):
            reader = None
        yield reader


def _subscribe_gpu(resources):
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
            raise OSError("GPU energy counter unavailable")
        resources.callback(release, obj)
        return obj

    def text(obj):
        buf = ct.create_string_buffer(128)
        if obj and copy_text(obj, buf, len(buf), utf8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    group = own(string(None, b"Energy Model", utf8))
    key = own(string(None, b"IOReportChannels", utf8))
    source = own(channels(group, None, 0, 0, 0))
    selected = own(mutable(None, 0, source))
    subscribed = ptr()
    subscription = own(subscribe(None, selected, ct.byref(subscribed), 0, None))
    if subscribed.value:
        own(subscribed)

    def read():
        data = sample(subscription, selected, None)
        if not data:
            return None
        try:
            array = get(data, key)
            total = None
            for i in range(count(array) if array else 0):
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
