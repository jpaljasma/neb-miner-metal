import asyncio
import io
import json
import struct
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from types import SimpleNamespace

from test_metal_stratum import miner_log, thermal_helpers

from mac_thermals import (ThermalHelpers, Thermals, _gpu_joules, _number, _sample, gpu_energy_reader,
                          gpu_throttle_reader, gpu_throttle_status)
from metal_tui import HardwareSampler, Session, cell_width, compact_difficulty, draw, footer_labels, gpu_efficiency, MinerCPU, read_events, watch, work_time
from metal_pool_endpoints import mode_request_path
from suprnova_stats import PoolStatus


class HelperControl(unittest.TestCase):
    def test_step_down_and_slower_recovery(self):
        policy = ThermalHelpers()
        sample = {("GPU_CLTM", "P5"): 0, ("GPU_CLTM", "NO_CLTM"): 0,
                  ("PMU_RC", "NONE"): 0, ("Throttle", "Total"): 0}

        def tick(hot=False, other=False):
            old = sample.copy()
            sample["GPU_CLTM", "NO_CLTM"] += 1
            sample["PMU_RC", "NONE"] += 1
            sample["GPU_CLTM", "P5"] += int(hot)
            sample["Throttle", "Total"] += int(other)
            return policy.update(old, sample)

        self.assertEqual(tick(True), 6)
        self.assertIsNone(policy.update(sample, sample))
        self.assertEqual([tick(True, True) for _ in range(8)], [6, 4, 4, 2, 2, 0, 0, 0])
        self.assertEqual([tick(other=True) for _ in range(6)], [0]*6)
        self.assertEqual([tick() for _ in range(4)], [0]*4)
        self.assertIsNone(policy.update(sample, None))
        self.assertIsNone(policy.update(sample, dict.fromkeys(sample, 0)))
        self.assertEqual([tick() for _ in range(16)], [0]*4 + [2]*5 + [4]*5 + [6]*2)

    def test_heartbeat_cleanup_and_unsupported_telemetry(self):
        async def run():
            event = Mock()
            with patch("mac_thermals.gpu_throttle_reader") as reader:
                reader.return_value.__enter__.return_value = None
                async with thermal_helpers(event) as path:
                    self.assertIsNone(path)
                event.assert_called_once_with("thermal_helpers_unavailable")
                reader.return_value.__enter__.return_value = Mock(
                    side_effect=[{("PWRCTRL", "CLTMLIMI"): n} for n in range(3)])
                heartbeat = asyncio.Event()
                async def step(seconds):
                    if reader.return_value.__enter__.return_value.call_count == 3:
                        heartbeat.set()
                        await asyncio.Future()
                with patch("test_metal_stratum.asyncio.sleep", step):
                    async with thermal_helpers(event) as path:
                        await asyncio.wait_for(heartbeat.wait(), 1)
                        self.assertEqual(path.read_bytes(), b"4")
                    self.assertFalse(path.parent.exists())
        asyncio.run(run())

    def test_dashboard_tracks_applied_cap_until_reap(self):
        s = Session()
        def emit(event, **fields):
            s.update(dict(event=event, utc="2026-12-16T12:00:00+00:00", **fields))
        emit("miner_started", thermal_helpers=True)
        self.assertEqual(s.helper_limit, 6)
        emit("miner_message", message="Metal CPU helper limit 0")
        self.assertEqual(s.helper_limit, 0)
        emit("miner_reaped")
        self.assertIsNone(s.helper_limit)


class Dashboard(unittest.TestCase):
    def test_s_key_requests_one_switch_for_current_connection(self):
        token = "ab" * 16
        for scheme, port, mode, target in (("tcp", 7804, "PPLNS", "SOLO"), ("ssl", 7807, "SOLO", "PPLNS")):
            with self.subTest(port=port), TemporaryDirectory() as directory:
                log = Path(directory) / "events.jsonl"
                events = [dict(event="pool_selected", endpoint=f"stratum+{scheme}://neb.suprnova.cc:{port}"),
                          dict(event="pool_mode_control", token=token), dict(event="authorized"),
                          dict(event="job", slot=2, height=30420)]
                log.write_text("".join(json.dumps(dict(utc="1970-01-01T00:01:00+00:00", connection=1, **row))
                                       + "\n" for row in events))
                screen = Mock()
                screen.getmaxyx.return_value = (30, 120)
                screen.getch.side_effect = [ord("s"), ord("s"), ord("q")]
                with log.open("rb") as stream, patch("metal_tui.time.time", return_value=61), \
                     patch("metal_tui.curses.curs_set"), patch("metal_tui.curses.has_colors", return_value=False), \
                     patch("metal_tui.HardwareSampler") as sampler, patch("metal_tui.PricePoller") as prices:
                    sampler.return_value.read.return_value = ("80%", "2%", Thermals())
                    prices.return_value.read.return_value = None
                    watch(screen, stream)
                footer = [call.args[2] for call in screen.addnstr.call_args_list if call.args[0:2] == (29, 1)]
                self.assertIn(f"{mode} · s switch to {target}", footer[0])
                self.assertIn(f"Switching to {target}", footer[1])
                self.assertEqual(set(log.parent.iterdir()), {log, mode_request_path(log, token)})

    def test_switch_requires_current_official_port_and_live_control(self):
        state = Session()
        def event(name, conn=1, **fields):
            state.update(dict(utc="1970-01-01T00:01:00+00:00", connection=conn, event=name, **fields))
        event("pool_selected", endpoint="stratum+tcp://custom.example:7804")
        event("pool_mode_control", token="ab" * 16)
        event("job", slot=2, height=30420)
        self.assertFalse(state.can_switch(60))
        event("pool_selected", 2, endpoint="stratum+tcp://neb.suprnova.cc:7804")
        event("job", 2, slot=2, height=30421)
        self.assertFalse(state.can_switch(60))
        event("pool_mode_control", 2, token="cd" * 16)
        self.assertTrue(state.can_switch(60))
        self.assertFalse(state.can_switch(81))
        event("paused", 2)
        self.assertFalse(state.can_switch(60))

    def test_switch_hint_fits_and_pool_report_cannot_choose_the_mode(self):
        for width in (28, 40, 58, 80, 120, 160):
            hint, metrics = footer_labels(Thermals(81, 90, 50), "98%", "2%", width, PoolStatus("SOLO"), "PPLNS")
            self.assertIn("PPLNS", hint)
            self.assertTrue("s→SOLO" in hint or "s switch to SOLO" in hint)
            self.assertLessEqual(cell_width(hint) + 2 + cell_width(metrics), width)

    def test_energy_units_and_missing_counter(self):
        for unit, count in (("J", 1), ("mJ", 1000), ("uJ", 10**6), ("µJ", 10**6), ("nJ", 10**9)):
            self.assertEqual(_gpu_joules(count, unit), 1)
        self.assertIsNone(_gpu_joules(-1, "nJ"))
        self.assertIsNone(_gpu_joules(1, "mW"))
        with patch("mac_thermals.ct.CDLL", side_effect=OSError), gpu_energy_reader() as reader:
            self.assertIsNone(reader)
        with patch("mac_thermals.ct.CDLL", side_effect=OSError), gpu_throttle_reader() as reader:
            self.assertIsNone(reader)

    def test_gpu_throttle_uses_only_new_events_and_residency(self):
        old = {("Throttle", "Total"): 10, ("Throttle", "HWPI"): 10,
               ("PMU_RC", "NONE"): 500, ("PMU_RC", "GPU0_TH"): 30, ("PMU_RC", "INVALID"): 0,
               ("GPU_CLTM", "P6"): 200, ("PWRCTRL", "PPMLIMIT"): 50}
        quiet = {**old, ("PMU_RC", "NONE"): 600}
        self.assertEqual(gpu_throttle_status(old, quiet), "No throttle reported")
        for key, label in [
            (("Throttle", "Total"), "Throttled · reason unknown"),
            (("Throttle", "HWPI"), "Throttled · HWPI"),
            (("PMU_RC", "GPU0_TH"), "Throttled · GPU0_TH"),
            (("GPU_CLTM", "P6"), "Thermal control (CLTM)"),
            (("PWRCTRL", "PPMLIMIT"), "Power limit (PPM)"),
            (("PMU_RC", "INVALID"), None),
        ]:
            with self.subTest(key=key):
                event = {**quiet, key: old[key] + 1}
                self.assertEqual(gpu_throttle_status(old, event), label)
                self.assertEqual(gpu_throttle_status(event, {**event, ("PMU_RC", "NONE"): 700}),
                                 "No throttle reported")
        for before, after in [(None, quiet), (old, None), (old, old), (quiet, old),
                              (old, {**quiet, ("Throttle", "Total"): 0}),
                              (old, {("PMU_RC", "NONE"): 600})]:
            self.assertIsNone(gpu_throttle_status(before, after))

    def test_efficiency_reports_throttling_independently_of_heat_and_energy(self):
        state = Session()
        state.update(dict(event="job", utc="1970-01-01T00:00:01+00:00", slot=2, height=30420))
        state.ticket_samples.extend([(2, 1), (4, 240_000_001)])

        def render(width, status, energy=(), now=4):
            screen = Mock()
            screen.getmaxyx.return_value = (24, width)
            draw(screen, state, "99%", (1, 2, 3), now, thermals=Thermals(gpu_c=101, throttle=status),
                 energy=energy)
            return " ".join(c.args[2][:c.args[3]] for c in screen.addnstr.call_args_list)

        energy = [(2, 20), (3, 60), (4, 100)]
        self.assertIn("3.00 MH/W · 40.0 W · No throttle reported", render(90, "No throttle reported", energy))
        self.assertIn("Throttle —", render(90, None, energy))
        self.assertIn("— · Throttled · HWPI", render(90, "Throttled · HWPI"))
        self.assertIn("3.00 MH/W · 40.0 W · Limit HWPI", render(42, "Throttled · HWPI", energy))
        self.assertNotIn("Throttled", render(90, "Throttled · HWPI", now=40))

    def test_efficiency_interpolates_energy_and_waits_for_complete_samples(self):
        tickets = [(1.5, 100), (3.5, 240_000_100)]
        # 10 + 40 + 30 joules over two seconds.
        energy = [(1, 100), (2, 120), (3, 160), (4, 220)]
        self.assertEqual(gpu_efficiency(tickets, energy, 4), "3.00 MH/W · 40.0 W")
        self.assertEqual(gpu_efficiency(tickets + [(4.5, 300_000_100)], energy, 4.5), "3.00 MH/W · 40.0 W")
        for bad in ([], energy[1:], energy[:-1], [(1, 0), (4, 20)], [(1, 50), (2, 0), (4, 40)],
                    [(1, 20), (2, 20), (4, 20)], [(1, 1), (2, 3), (4, float("inf"))]):
            self.assertEqual(gpu_efficiency(tickets, bad, 4), "—")
        self.assertEqual(gpu_efficiency(tickets, energy, 20), "—")
        self.assertEqual(gpu_efficiency(tickets[::-1], energy, 4), "—")

    def test_efficiency_uses_wall_time_and_resets_at_worker_boundaries(self):
        state = Session()

        def event(kind, at, conn=1, **fields):
            state.update(dict(event=kind, slot=2, connection=conn,
                              utc=datetime.fromtimestamp(at, timezone.utc).isoformat(), **fields))

        event("job", 1, height=30420)
        event("slot_sample", 2, evaluated=1, work_ns=100)
        event("slot_sample", 4, evaluated=240_000_001, work_ns=10**9 + 100)
        for width, height in ((72, 24), (45, 12)):
            screen = Mock()
            screen.getmaxyx.return_value = (height, width)
            draw(screen, state, "90%", (1, 2, 3), 4, energy=[(2, 20), (3, 60), (4, 100)])
            self.assertTrue(any("3.00 MH/W · 40.0 W" in c.args[2][:c.args[3]]
                                for c in screen.addnstr.call_args_list))
        for kind in ("slot_final", "miner_reaped", "miner_started", "reconnect", "paused", "error"):
            state.ticket_samples.append((4, 100))
            event(kind, 5)
            self.assertFalse(state.ticket_samples)
        event("slot_sample", 6, evaluated=240_000_101, work_ns=10**9 + 200)
        event("slot_sample", 7, conn=2, evaluated=20, work_ns=100)
        self.assertEqual(list(state.ticket_samples), [(7, 20)])
        event("slot_sample", 8, conn=2, evaluated=10, work_ns=200)
        self.assertFalse(state.ticket_samples)

    def test_screening_tracks_last_rate_across_gaps_and_connections(self):
        state = Session()
        model = state.models[2]

        def event(kind, conn=1, **fields):
            state.update(dict(event=kind, slot=2, connection=conn,
                              utc="1970-01-01T00:01:00+00:00", **fields))

        event("job", height=30420)
        event("slot_sample", evaluated=10, screened=100, work_ns=100)
        event("slot_sample", evaluated=21, screened=300, work_ns=200)
        event("slot_final", evaluated=21, screened=300, work_ns=200)
        self.assertEqual(model.last_rate, 110e6)
        self.assertEqual(model.screening, "2.000 GN/s · 5.50% eligible")
        for width, height in ((58, 18), (45, 12)):
            screen = Mock()
            screen.getmaxyx.return_value = (height, width)
            draw(screen, state, "85%", (1, 2, 3), 60)
            self.assertTrue(any(model.screening in c.args[2][:c.args[3]] for c in screen.addnstr.call_args_list))

        for i, count in enumerate((None, "bad", 600, 550, 550), 3):
            event("slot_sample", evaluated=i * 10, work_ns=i * 100, screened=count)
            self.assertEqual(model.screening, "—")
        event("slot_sample", conn=2, evaluated=8, screened=40, work_ns=50)
        self.assertEqual(model.screening, "0.800 GN/s · 20.00% eligible")
        self.assertEqual(model.tickets, 78)
        event("slot_sample", conn=2, evaluated=8, screened=100, work_ns=100)
        self.assertEqual(model.screening, "1.200 GN/s · 0.00% eligible")

    def test_combined_dashboard_counts_one_ticket_and_uses_combined_solo_rate(self):
        state = Session()

        def event(name, at, **fields):
            stamp = datetime.fromtimestamp(at, timezone.utc).isoformat()
            state.update(dict(event=name, utc=stamp, connection=1, **fields))

        event("job", 1000, slot=0, height=30418, nbits="a7800000")
        event("slot_sample", 1100, slot=0, evaluated=100_000, work_ns=50 * 10**9)
        event("slot_sample", 1100, slot=1, evaluated=50_000, work_ns=50 * 10**9)
        event("job", 1101, slot=2, height=30420, nbits="a7800000")
        event("miner_message", 1102, message="active scanner slot 2 combined")
        event("submitted", 1103, slot=2, request=3)
        event("accepted", 1104, slot=2, request=3, latency_ms=31)
        event("slot_sample", 1222, slot=1, evaluated=75_000, work_ns=55 * 10**9)
        self.assertIn("collecting combined", state.solo_advisory(1222))
        event("slot_sample", 1222, slot=2, evaluated=24_200, work_ns=100 * 10**9)
        event("slot_final", 1222, slot=2, evaluated=24_200, work_ns=100 * 10**9)
        self.assertEqual([m.accepted for m in state.models], [0, 0, 1])
        self.assertEqual(state.models[2].tickets, 24_200)
        self.assertEqual(state.models[2].screening, "—")
        self.assertEqual(state.models[2].engine, "combined")
        self.assertEqual(state.models[2].ack_ms, 31)
        self.assertIn("Combined share accepted", [text for _, _, text in state.recent])
        with patch("metal_tui.chance_of_block", return_value=0.1) as chance:
            self.assertIn("10%", state.solo_advisory(1222))
            chance.assert_called_once_with(state.block_target, 200)
        for width, height in ((100, 28), (45, 12)):
            screen = Mock()
            screen.getmaxyx.return_value = (height, width)
            draw(screen, state, "85%", (1, 2, 3), 1222)
            self.assertTrue(any("COMBINED" in call.args[2].upper() for call in screen.addnstr.call_args_list))

    def test_quote_shares_the_header_with_status_and_sky_poll(self):
        quote = SimpleNamespace(price=0.375, change=-12.5, stale=False, fetched_at=datetime.fromtimestamp(0, timezone.utc))
        state = Session()
        state.pid, state.status, state.last = 123, "Mining", 60
        state.sky_activity = dict(phase="idle", wait_s=55, last_threads=1, search_ms=25,
                                  utc="1970-01-01T00:01:00+00:00")
        for width, height in ((140, 40), (80, 24), (58, 24), (40, 12)):
            screen = Mock()
            screen.getmaxyx.return_value = (height, width)
            draw(screen, state, "80%", (1, 2, 3), 60, quote=quote)
            top = sorted((x, val[:size]) for y, x, val, size, _ in
                         (call.args for call in screen.addnstr.call_args_list) if y == 0 and val)
            self.assertTrue(any("0.3750" in value for _, value in top))
            for (left, val), (right, _) in zip(top, top[1:]):
                self.assertLessEqual(left + cell_width(val), right)
            if width >= 80:
                self.assertTrue(any("-12.50% 24h" in value for _, value in top))
                self.assertTrue(any("Next poll 55s" in value for _, value in top))
        quote.stale = True
        screen = Mock()
        screen.getmaxyx.return_value = (24, 80)
        draw(screen, state, "80%", (1, 2, 3), 3600, quote=quote)
        self.assertTrue(any("stale 60m" in c.args[2] and c.args[-1] == 3 for c in screen.addnstr.call_args_list))

    def test_display_units(self):
        self.assertEqual(compact_difficulty("2340000000"), "2.34G")
        self.assertEqual(compact_difficulty("1234567"), "1.23M")
        self.assertEqual(compact_difficulty("999999999"), "1.00G")
        self.assertEqual(compact_difficulty("12.5"), "12.5")
        self.assertEqual(compact_difficulty(None), "—")
        self.assertEqual(work_time(0), "0s")
        self.assertEqual(work_time(1_200_000_000), "1.2s")
        self.assertEqual(work_time(65 * 10**9), "1m 05s")
        self.assertEqual(work_time(3605 * 10**9), "1h 00m 05s")
        self.assertEqual(work_time(90061 * 10**9), "1d 01h 01m 01s")

    def test_sky_config_survives_reconnect_and_process_stats_reset(self):
        s = Session()
        def event(name, conn, **fields):
            s.update(dict(utc="2026-11-27T12:00:00+00:00", connection=conn, event=name, **fields))
        event("start", 0)
        self.assertEqual(s.sky_threads, 0)
        event("start", 0, sky_threads=2)
        event("miner_started", 1, pid=111)
        event("sky_sample", 1, curves=11, batches=1, refused=0, errors=0)
        self.assertEqual((s.pid, s.sky_threads, s.sky_sample["curves"]), (111, 2, 11))
        event("sky_activity", 1, phase="idle", wait_s=55, last_threads=2, search_ms=34)
        self.assertEqual(s.sky_activity["last_threads"], 2)
        event("miner_reaped", 1)
        self.assertIsNone(s.sky_activity)
        self.assertIsNone(s.pid)
        event("tcp_connected", 2)
        self.assertEqual((s.pid, s.sky_threads, s.sky_sample), (None, 2, None))

    @patch("metal_tui.time.monotonic", side_effect=[1, 6, 11, 16, 27])
    @patch("metal_tui.subprocess.run")
    def test_cpu_time_includes_short_lived_helpers(self, run, clock):
        cpu = MinerCPU()
        self.assertEqual(cpu.read(None), "—")
        run.assert_not_called()
        run.return_value.stdout = "99:58.50 /a path/neb-miner-metal\n"
        self.assertEqual(cpu.read(17), "—")
        run.return_value.stdout = "100:22.00 /a path/neb-miner-metal\n"
        self.assertEqual(cpu.read(17), "470.0%")
        self.assertIn("time=,comm=", run.call_args.args[0])
        self.assertEqual(cpu.read(18), "—")
        run.return_value.stdout = "0:01.00 neb-miner-metal"
        self.assertEqual(cpu.read(18), "—")
        run.return_value.stdout = "0:10.00 neb-miner-metal"
        self.assertEqual(cpu.read(18), "—")

    @patch("metal_tui.subprocess.run")
    def test_cpu_time_drops_unusable_samples(self, run):
        cpu = MinerCPU()
        for output in ("0:02.00 /another-process", "invalid neb-miner-metal", "0:nan neb-miner-metal"):
            run.return_value.stdout = output
            self.assertEqual(cpu.read(17), "—")
            run.return_value.stdout = "0:10.00 neb-miner-metal"
            self.assertEqual(cpu.read(17), "—")
        self.assertEqual(cpu.read(None), "—")
        self.assertEqual(cpu.read(17), "—")

    def test_sensor_decoding_and_fan_percentage(self):
        self.assertEqual(_number(b"flt ", struct.pack("<f", 76.25)), 76.25)
        self.assertEqual(_number(b"fpe2", (2400 * 4).to_bytes(2, "big")), 2400)
        self.assertEqual(_number(b"sp78", bytes([64, 128])), 64.5)
        self.assertIsNone(_number(b"flt ", b""))
        self.assertIsNone(_number(b"flt ", struct.pack("<f", float("nan"))))
        data = {"Tp01": 75.0, "Tp09": 80.5, "Tg0T": 84.25, "Tg05": 0,
                "FNum": 2, "F0Ac": 3000, "F0Mx": 6000, "F1Ac": 2900, "F1Mx": 4000}
        self.assertEqual(_sample(data.get, True), Thermals(80.5, 84.25, 72.5))
        self.assertEqual(_sample(data.get, False), Thermals(fan_percent=72.5))
        self.assertEqual(_sample({"FNum": 1, "F0Ac": 0, "F0Mx": 4000}.get, True), Thermals(fan_percent=0))
        self.assertEqual(_sample({"FNum": 1, "F0Ac": 1700, "F0Mx": 0}.get, True), Thermals())

    def test_footer_keeps_utilization_with_its_temperature(self):
        _, empty = footer_labels(Thermals(), "unavailable", "—", 78)
        self.assertEqual(empty, "▦ — —    🎮 — —    🌀 —")
        values = Thermals(100, 101, 100)
        _, narrow = footer_labels(values, "100%   1.20 GiB", "124.3%", 38)
        self.assertEqual(narrow, "▦ 100°C 124.3%  🎮 101°C 100%  🌀 100%")
        self.assertLessEqual(cell_width(narrow), 38)
        self.assertEqual(footer_labels(values, "100%", "124.3%", 14)[1], "▦ 100°C 124.3%")

    def test_pool_footer_reserves_space_for_pool_report_before_thermals(self):
        thermals = Thermals(80, 85, 42)
        for width, expected in ((100, "Pool reports SOLO + PPLNS"), (40, "Pool reports SOLO + PPLNS"),
                                (22, "Pool: SOLO + PPLNS")):
            with self.subTest(width=width):
                screen = Mock()
                screen.getmaxyx.return_value = (24, width)
                draw(screen, Session(), "85%", (1, 2, 3), 1_000, "22.5%", thermals, PoolStatus("SOLO + PPLNS"))
                footer = [(x, value) for y, x, value, _, _ in
                          (call.args for call in screen.addnstr.call_args_list) if y == 23]
                self.assertTrue(footer[0][1].startswith(expected))
                if len(footer) == 2:
                    self.assertLess(footer[0][0] + cell_width(footer[0][1]), footer[1][0])
                if width == 100:
                    self.assertIn("🌀 42%", footer[-1][1])
        for width, status, label in (
            (75, PoolStatus(), "Awaiting pool report"),
            (13, PoolStatus(), "Pool pending"),
            (75, PoolStatus("SOLO", 42), "Last pool report SOLO · share 42s ago"),
            (22, PoolStatus("SOLO", 42), "Last pool: SOLO (42s)"),
            (20, PoolStatus("SOLO + PPLNS", 42), "Last: SOLO + PPLNS"),
            (75, None, "q"),
        ):
            with self.subTest(width=width, status=status):
                left, _ = footer_labels(thermals, "85%", "22.5%", width, status)
                self.assertTrue(left.startswith(label), left)

    def test_pool_login_requires_authorization_and_live_work_after_opening(self):
        state = Session()

        def event(name, at, conn=1, **fields):
            stamp = datetime.fromtimestamp(at, timezone.utc).isoformat()
            state.update(dict(event=name, utc=stamp, connection=conn, **fields))

        event("start", 900, conn=0, worker="test-worker")
        event("miner_started", 950, pid=10)
        event("job", 960, slot=0, height=100)
        self.assertIsNone(state.pool_login(970, 955))
        event("authorized", 975)
        event("job", 980, slot=0, height=100)
        self.assertIsNone(state.pool_login(985, 983))
        event("sky_batch_received", 985, curves=1)
        self.assertIsNone(state.pool_login(987, 983))
        event("slot_sample", 989, slot=0, evaluated=123, work_ns=20)
        login = state.pool_login(990, 983)
        self.assertEqual((login.worker, login.connection, login.authorized_at), ("test-worker", 1, 975))
        self.assertIsNone(state.pool_login(1009, 983))
        event("reconnect", 995)
        self.assertIsNone(state.pool_login(996, 983))
        event("miner_started", 997, conn=2, pid=11)
        event("authorized", 998, conn=2)
        event("job", 999, conn=2, slot=1, height=101)
        self.assertEqual(state.pool_login(1000, 983).connection, 2)
        event("miner_reaped", 1001, conn=2)
        self.assertIsNone(state.pool_login(1002, 983))


    def test_solo_advice_uses_wall_rate_and_latest_target_across_reconnects(self):
        state = Session()

        def event(name, at, conn=1, **fields):
            stamp = datetime.fromtimestamp(at, timezone.utc).isoformat()
            state.update(dict(event=name, utc=stamp, connection=conn, **fields))

        event("job", 1001, slot=0, height=100, nbits="bc800000", difficulty="100")
        event("slot_sample", 1012, slot=0, evaluated=3_000_000_000, work_ns=10_000_000_000)
        event("job", 1013, slot=1, height=101, nbits="bc800000", difficulty="1")
        event("slot_sample", 1020, slot=1, evaluated=2_000_000_000, work_ns=5_000_000_000)
        event("slot_sample", 1100, slot=1, evaluated=4_000_000_000, work_ns=10_000_000_000)
        self.assertIn("collecting", state.solo_advisory(1100))
        event("slot_sample", 1121, slot=1, evaluated=9_000_000_000, work_ns=20_000_000_000)
        self.assertEqual(state.solo_advisory(1121), "Solo 24h est. 21.8% · PPLNS advised")

        for width in (22, 58, 100):
            with self.subTest(width=width):
                screen = Mock()
                screen.getmaxyx.return_value = (18, width)
                draw(screen, state, "—", (1, 2, 3), 1121, pool_status=PoolStatus("PPLNS"))
                writes = [(y, x, text[:n]) for y, x, text, n, _ in
                          (call.args for call in screen.addnstr.call_args_list)]
                self.assertTrue(any(y < 17 and "21.8%" in text and "PPLNS" in text for y, _, text in writes))
                self.assertTrue(any(y == 17 and "PPLNS" in text and "21.8%" not in text for y, _, text in writes))
        self.assertIn("awaiting live job", state.solo_advisory(1141))
        event("slot_final", 1121, slot=1, evaluated=9_000_000_000, work_ns=20_000_000_000)
        event("reconnect", 1122)
        self.assertIn("awaiting live job", state.solo_advisory(1122))

        event("job", 1150, conn=2, slot=1, height=103, nbits="bc800000")
        self.assertIn("collecting", state.solo_advisory(1150))
        event("slot_sample", 1240, conn=2, slot=1, evaluated="bad", work_ns=1)
        event("slot_sample", 1241, conn=2, slot=1, evaluated=12_000_000_000, work_ns=20_000_000_000)
        self.assertEqual(state.solo_advisory(1241), "Solo 24h est. 21.8% · PPLNS advised")
        event("slot_sample", 1241, conn=2, slot=1, evaluated=12, work_ns=1)
        self.assertEqual(state.solo_advisory(1241), "Solo 24h est. 21.8% · PPLNS advised")
        event("job", 1242, conn=2, slot=0, height=104, nbits="bad")
        self.assertIn("awaiting block target", state.solo_advisory(1242))
        event("job", 1243, conn=2, slot=0, height=104, nbits="be800000")
        self.assertEqual(state.solo_advisory(1243), "Solo 24h est. 62.6% · solo lottery viable")

    def test_slow_sensor_reader_leaves_the_viewer_responsive(self):
        entered, release = threading.Event(), threading.Event()
        measured = Thermals(83, 90, 55)
        def slow_read():
            entered.set()
            release.wait(2)
            return measured
        sampler = HardwareSampler()
        with patch("metal_tui.device_usage", return_value="75%"), \
             patch("metal_tui.MinerCPU.read", return_value="12%"), \
             patch("metal_tui.read_thermals", side_effect=slow_read) as read:
            try:
                self.assertEqual(sampler.read(True, 17), ("—", "—", Thermals()))
                self.assertTrue(entered.wait(1))
                self.assertEqual(sampler.read(True, 17), ("—", "—", Thermals()))
            finally:
                sampler.close()
                release.set()
                sampler._thread.join(1)
            self.assertEqual(sampler.read(True, 17), ("75%", "12%", measured))
            self.assertEqual(sampler.read(True, 18), ("75%", "—", measured))
            self.assertEqual(sampler.read(False, None), ("—", "—", measured))
            with patch("metal_tui.time.monotonic", return_value=sampler._sample[0] + 11):
                self.assertEqual(sampler.read(True, 17), ("—", "—", Thermals()))
            read.assert_called_once()

    def test_shows_selected_pool_transport(self):
        state = Session()
        for event, details, expected in (("tcp_connected", {}, "TCP"), ("tls_connected", {"tls": "TLSv1.3"}, "TLSv1.3")):
            state.update(dict(event=event, utc="2026-11-27T12:00:00+00:00", **details))
            self.assertEqual(state.transport, expected)

    def test_header_follows_connected_socket_across_reconnects(self):
        state = Session()
        def event(name, conn=1, **fields):
            state.update(dict(utc="2026-11-27T12:00:00+00:00", connection=conn, event=name, **fields))

        def visible(size, now=None):
            screen = Mock()
            screen.getmaxyx.return_value = size
            draw(screen, state, "80%", (1, 2, 3), state.last if now is None else now)
            return "\n".join(c.args[2][:c.args[3]] for c in screen.addnstr.call_args_list)

        primary = "stratum+tcp://primary.example:7804"
        event("start", pool_endpoints=[primary])
        event("pool_probe", endpoint=primary)
        event("pool_connect_failed", endpoint=primary)
        self.assertIsNone(state.pool_server)
        event("pool_selected", endpoint=primary)
        event("tcp_connected")
        event("job", slot=1, height=11)
        for size in ((40, 140), (24, 80), (18, 58), (12, 40)):
            with self.subTest(size=size):
                self.assertIn("primary.example:7804", visible(size))
        self.assertNotIn("primary.example", visible((24, 80), state.last + 21))
        event("reconnect")
        self.assertIsNone(state.pool_server)
        event("pool_probe", 2, endpoint=primary)
        self.assertIsNone(state.pool_server)
        event("pool_selected", 2, endpoint="stratum+ssl://[2001:db8::1]:7806")
        event("tls_connected", 2, tls="TLSv1.3")
        self.assertIn("[2001:db8::1]:7806", visible((24, 80)))
        self.assertNotIn("primary.example", visible((24, 80)))
        event("summary", 2)
        self.assertIsNone(state.pool_server)
        event("pool_selected", 3, endpoint="stratum+tcp://neb.suprnova.cc:7804")
        event("tcp_connected", 3)
        self.assertIn("neb.suprnova.cc:7804 (Germany)", visible((24, 80)))

    def test_malformed_endpoint_is_hidden_and_long_host_keeps_port(self):
        state = Session()
        def select(endpoint):
            state.update(dict(utc="2026-11-27T12:00:00+00:00", event="pool_selected", endpoint=endpoint))
        for invalid in (None, "stratum+tcp://user:secret@example.net:7804", "garbage"):
            select(invalid)
            self.assertIsNone(state.pool_server)
        select("stratum+tcp://" + "a"*40 + ".example:7804")
        screen = Mock()
        screen.getmaxyx.return_value = (12, 40)
        draw(screen, state, "80%", (1, 2, 3), state.last)
        self.assertTrue(any(c.args[2][:c.args[3]].endswith("…:7804") for c in screen.addnstr.call_args_list))

    def test_health_check_and_switch_leave_connected_server_in_place(self):
        state = Session()
        current = "stratum+tcp://primary.example:7804"
        candidate = "stratum+tcp://candidate.example:7804"

        def event(name, conn=1, **fields):
            state.update(dict(utc="2026-11-27T12:00:00+00:00", connection=conn, event=name, **fields))

        event("pool_selected", endpoint=current)
        event("tcp_connected")
        event("pool_health_check", current=current, best=candidate, current_ms=82, best_ms=30,
              healthy=2, total=3, consecutive_better=2)
        event("pool_health_switch", current=current, target=candidate)
        self.assertEqual(state.pool_server, "primary.example:7804")
        self.assertEqual(state.status, "Connected")

        screen = Mock()
        screen.getmaxyx.return_value = (40, 140)
        draw(screen, state, "80%", (1, 2, 3), state.last)
        visible = "\n".join(c.args[2][:c.args[3]] for c in screen.addnstr.call_args_list)
        self.assertIn("Pool check · 2/3 healthy · subscribe RTT 82→30 ms · 2 better in a row", visible)
        self.assertIn("· candidate.example:7804", visible)
        self.assertIn("Pool switch requested → candidate.example:7804", visible)

        event("pool_selected", 2, endpoint=candidate)
        self.assertEqual(state.pool_server, "candidate.example:7804")

    def test_health_activity_retains_pool_events_and_hides_invalid_endpoints(self):
        state = Session()
        current = "stratum+tcp://primary.example:7804"
        invalid = "stratum+tcp://user:secret@example.net:7804"

        def event(name, **fields):
            state.update(dict(utc="2026-11-27T12:00:00+00:00", connection=1, event=name, **fields))

        event("authorized")
        event("rejected", slot=0, code=21)
        for _ in range(15):
            event("pool_health_check", current=current, best=current, current_ms=40, best_ms=40,
                  healthy=1, total=2, consecutive_better=0)
        self.assertTrue(state.recent[-1][2].endswith("subscribe RTT 40 ms · current fastest"))
        for seconds, label in [(0, "auto 2/3"), (45, "cooldown 45s")]:
            event("pool_health_check", current=current, best="stratum+tcp://candidate.example:7804",
                  current_ms=100, best_ms=87, healthy=2, total=2, consecutive_better=2,
                  wins_required=3, cooldown_s=seconds)
            self.assertIn(label, state.recent[-1][2])
        event("pool_health_check", current=current, best=invalid, current_ms=None, best_ms=None,
              healthy=0, total=2, consecutive_better=0)
        event("pool_health_switch", current=current, target=invalid)

        self.assertEqual([row[1:] for row in state.recent], [
            ("authorized", "Pool login accepted"),
            ("rejected", "Kepler share rejected · code 21"),
            ("pool_health_check", "Pool check · 0/2 healthy · no candidate"),
            ("pool_health_switch", "Pool switch requested → unknown endpoint"),
        ])

    def test_slot_rate_peak_and_replies_stay_with_original_model(self):
        s=Session()
        def add(event,**kw):
            s.update(dict(event=event,utc="2026-11-27T12:00:00+00:00",connection=1,**kw))
        add("job",slot=0,height=10,difficulty="123")
        add("submitted",slot=0,request=3)
        add("slot_sample",slot=0,evaluated=10_000_000,work_ns=1_000_000_000)
        add("job",slot=1,height=11,difficulty="456")
        add("rejected",slot=0,request=3,code=21,latency_ms=143)
        add("block_candidate",slot=0)
        add("block_candidate")  # Older sessions did not record the model.
        add("slot_sample",slot=0,evaluated=10_000_000,work_ns=1_000_000_000)
        add("slot_sample",slot=1,evaluated=100_000_000,work_ns=500_000_000)
        kepler, tess, _ = s.models
        self.assertEqual((kepler.peak, tess.peak), (10e6, 200e6))
        self.assertEqual((kepler.last_rate, tess.last_rate), (10e6, 200e6))
        self.assertEqual((kepler.difficulty, tess.difficulty), ("123", "456"))
        self.assertEqual((kepler.rejected, kepler.stale, tess.rejected), (1, 1, 0))
        self.assertEqual((kepler.ack_ms, tess.ack_ms), (143, None))
        self.assertEqual((kepler.candidates, tess.candidates), (1, 0))

    def test_compact_and_full_views_show_both_model_rates(self):
        class Screen:
            def __init__(self, size):
                self.size = size
                self.lines = []
                self.writes = []

            def getmaxyx(self):
                return self.size

            def addnstr(self, y, x, value, n, style):
                self.lines.append(value[:n])
                self.writes.append((y,x,value[:n]))

            def erase(self):
                pass

            def refresh(self):
                pass

        state = Session()
        for slot, model in enumerate(state.models):
            model.add_work(10_000_000 * (slot + 1), 1_000_000_000)
        state.sky_threads = 2
        state.models[0].difficulty = "2340000000"
        for size in ((12, 40), (24, 80), (40, 140)):
            with self.subTest(size=size):
                screen = Screen(size)
                draw(screen, state, "72%   1.00 GiB", (0, 0, 0), 0, "23.4%", Thermals(83, 90, 55))
                footer = [(x, v) for y, x, v in screen.writes if y == size[0] - 1]
                x, metrics = footer[-1]
                self.assertEqual(metrics, "▦ 83°C 23.4%    🎮 90°C 72%    🌀 55%")
                self.assertEqual(x + cell_width(metrics), size[1] - 1)
                if len(footer) > 1:
                    hx, hint = footer[0]
                    self.assertTrue(hint.startswith("q"))
                    self.assertLess(hx + len(hint), x)
                content = "\n".join(screen.lines).upper()
                gpu_y, gpu_x = next((y,x) for y,x,v in screen.writes if v.startswith("GPU"))
                cpu_y, cpu_x = next((y,x) for y,x,v in screen.writes if v.startswith("CPU"))
                self.assertEqual((cpu_y, cpu_x), (gpu_y + 1, gpu_x))
                if size[1] >= 58:
                    self.assertIn("2.34G", content)
                for value in ("KEPLER", "TESS", "10.00 MH/S", "20.00 MH/S", "23.4%", "SKY SEARCH  ON"):
                    self.assertIn(value, content)

        state.pid, state.status = 123, "Mining"
        state.sky_activity = dict(phase="idle", wait_s=55, last_threads=2, search_ms=34, utc="1970-01-01T00:00:00+00:00")
        screen = Screen((40, 140))
        draw(screen, state, "—", (0, 0, 0), 2)
        self.assertIn("Next poll 53s · last 2T/34ms", screen.lines)
        self.assertIn("SKY SEARCH  IDLE · 2 threads", screen.lines)

    def test_only_the_active_model_header_is_green(self):
        state = Session()

        def event(name, **fields):
            state.update(dict(event=name, utc="2026-11-27T12:00:00+00:00", connection=1, **fields))

        def check(phase, states, active=None, elapsed=0):
            green, neutral, alert = 1, 2, 3
            for size in ((12, 40), (24, 80)):
                with self.subTest(phase=phase, size=size):
                    screen = Mock()
                    screen.getmaxyx.return_value = size
                    draw(screen, state, "—", (green, neutral, alert), state.last + elapsed)
                    writes = [call.args for call in screen.addnstr.call_args_list]
                    for slot, (name, label) in enumerate(zip(("Kepler", "TESS"), states)):
                        marker = "*" if slot == active else " "
                        prefix = f"{marker}{name}" if size[1] < 58 else f"╭─ {name.upper()}  {label} "
                        styles = [style for _, _, value, _, style in writes if value.startswith(prefix)]
                        self.assertEqual(styles, [green if slot == active else neutral])

        check("waiting", ("WAITING", "WAITING"))
        event("job", slot=0, height=10)
        check("Kepler mining", ("ACTIVE", "WAITING"), active=0)
        event("job", slot=1, height=11)
        check("TESS mining", ("LAST", "ACTIVE"), active=1)
        check("stale data", ("LAST", "LAST"), elapsed=21)
        event("paused")
        check("paused", ("LAST", "LAST"))
        event("job", slot=0, height=12)
        event("reconnect")
        check("reconnecting", ("LAST", "LAST"))
        event("job", slot=0, height=13)
        event("miner_reaped")
        check("worker exited", ("LAST", "LAST"))

    def test_short_sky_batches_reach_recent_activity_and_leave_room_for_pool_events(self):
        state = Session()
        class Monitor:
            def event(self, name, **fields):
                state.update(dict(utc="2026-11-27T12:00:00+00:00", connection=1, event=name, **fields))
        monitor = Monitor()
        monitor.event("authorized")

        async def replay():
            reader = asyncio.StreamReader()
            for outcome in ["accepted", "already_settled", "refused", "unconfirmed"]:
                reader.feed_data(b"sky batch received 64 curves\n")
                reader.feed_data(f"sky result {outcome} 64 curves\n".encode())
                reader.feed_data(b"sky search: 64 light curves in 1 batches, 0 refused, 0 failed requests\n")
                reader.feed_data(b"sky activity idle wait_s 55 last_threads 10 search_ms 1000\n")
            reader.feed_eof()
            await miner_log(SimpleNamespace(stderr=reader), monitor)
        asyncio.run(replay())
        self.assertEqual([row[1:] for row in state.recent], [
            ("authorized", "Pool login accepted"),
            ("sky_batch_received", "Sky batch received · 64 curves"),
            ("sky_result_warning", "Sky result refused · 64 curves"),
            ("sky_batch_received", "Sky batch received · 64 curves"),
            ("sky_result_warning", "Sky result unconfirmed · 64 curves"),
        ])
        self.assertEqual(state.models[0].rejected + state.models[1].rejected, 0)

    def test_older_sky_samples_report_only_new_accepted_results(self):
        state = Session()
        for curves, batches in [(0, 0), (64, 1), (64, 1), (192, 3)]:
            state.update(dict(utc="2026-11-27T12:00:00+00:00", connection=1, event="sky_sample",
                              curves=curves, batches=batches, errors=0, refused=0))
        self.assertEqual([row[2] for row in state.recent], [
            "Sky 1 batch accepted · 64 curves", "Sky 2 batches accepted · 128 curves"])

    def test_sky_header_recovers_while_lifetime_error_counts_stay_nonzero(self):
        state = Session()
        now = 1000
        green, dim, alert = 1, 2, 3

        def event(name, **fields):
            state.update(dict(event=name, connection=1, utc=datetime.fromtimestamp(now, timezone.utc).isoformat(),
                              **fields))

        def header():
            screen = Mock()
            screen.getmaxyx.return_value = (40, 140)
            draw(screen, state, "—", (green, dim, alert), now)
            return {c.args[2]: c.args[4] for c in screen.addnstr.call_args_list if c.args[0] < 5}

        event("start", sky_threads=10)
        event("miner_started", pid=123)
        event("job", slot=0, height=100)
        event("sky_result", outcome="unconfirmed", curves=64)
        event("sky_sample", curves=128, batches=2, refused=1, errors=2)
        event("sky_activity", phase="backoff", wait_s=30, last_threads=0, search_ms=0)
        self.assertEqual(header()["SKY SEARCH  BACKOFF · 10 threads"], alert)
        self.assertIn("Retry in 30s", header())
        self.assertIn("128 curves · 2 batches", header())

        event("sky_batch_received", curves=64)
        recovered = header()
        self.assertEqual(recovered["SKY SEARCH  SEARCH · 10 threads"], green)
        self.assertNotIn("Retry in 30s", recovered)
        event("sky_result", outcome="accepted", curves=64)
        event("sky_sample", curves=192, batches=3, refused=1, errors=2)
        self.assertEqual(header()["192 curves · 3 batches"], dim)
        self.assertTrue(any(row[1] == "sky_result_warning" for row in state.recent))

        event("sky_result", outcome="already_settled", curves=64)
        self.assertIn("SKY SEARCH  FETCH · 10 threads", header())
        self.assertIn("192 curves · 3 batches", header())

    def test_partial_record_and_reconnect_accounting(self):
        def line(name, conn, **fields):
            return json.dumps(dict(utc="2026-11-27T12:00:00+00:00",event=name,connection=conn,**fields)).encode()+b"\n"
        data = (line("sample",1,rate=20,attempts=70)
                +line("slot_sample",1,slot=0,evaluated=70,work_ns=100)
                +line("slot_final",1,slot=0,evaluated=80,work_ns=110)
                +line("miner_final",1,attempts=80)
                +line("slot_sample",2,slot=0,evaluated=15,work_ns=20)
                +line("accepted",2,slot=0,latency_ms=150))
        stream=io.BytesIO(data[:-3])
        state=Session()
        read_events(stream,state)
        self.assertEqual(state.models[0].accepted, 0)
        pos=stream.tell()
        stream.seek(0,2)
        stream.write(data[-3:])
        stream.seek(pos)
        read_events(stream,state)
        kepler = state.models[0]
        self.assertEqual((kepler.tickets, kepler.work_ns), (95, 130))
        self.assertEqual(kepler.accepted, 1)
        self.assertEqual(kepler.ack_ms, 150)


if __name__=="__main__":
    unittest.main()
