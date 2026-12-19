"""Run the launcher against fake Terminal and process inspection commands."""

import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from metal_pool_endpoints import SUPRNOVA_HOSTS


ROOT = Path(__file__).resolve().parents[1]
EU = "stratum+tcp://neb.suprnova.cc:7804"
US = "stratum+tcp://stratum-us.suprnova.cc:7804"
CUSTOM = "stratum+tcp://custom.example:7804"
WORKER = "neb-miner-metal"
TOOLS = ("metal_launch_config.py", "metal_pool_endpoints.py", "suprnova_stats.py")

STUB = '''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

command = Path(sys.argv[0]).name
if command == "pgrep":
    if os.environ.get("FAKE_PGREP_ERROR"):
        sys.exit(3)
    if not os.environ.get("FAKE_ACTIVE_LOG"):
        sys.exit(1)
    print("12345")
elif command == "lsof":
    print("f3\\naw\\nn" + os.environ["FAKE_ACTIVE_LOG"])
elif command == "ps":
    print(os.environ["FAKE_PS"])
elif command == "osascript":
    sys.stdin.read()
    args = sys.argv[2:]
    with Path(os.environ["FAKE_TERMINALS"]).open("a") as stream:
        print(json.dumps(args), file=stream)
    if "--log" in args:
        Path(args[args.index("--log") + 1]).write_text('{"event":"start"}\\n')
'''


@unittest.skipUnless(shutil.which("zsh") and Path("/usr/bin/awk").exists(), "requires launcher shell utilities")
class Launcher(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.transcript = self.root / "terminals.jsonl"
        self.pool_file = self.root / ".neb-pool-url"
        self.launcher = self.root / "start-neb.command"
        self.env = dict(os.environ, FAKE_TERMINALS=str(self.transcript), PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("FAKE_ACTIVE_LOG", None)
        self.env.pop("FAKE_PGREP_ERROR", None)
        (self.root / "tools").mkdir()
        for name in TOOLS:
            shutil.copy(ROOT / "tools" / name, self.root / "tools" / name)
        (self.root / "build").mkdir()
        (self.root / "build/neb-datasets.bin").write_text("fixture")
        (self.root / ".neb-payout-address").write_text("fixture")
        miner = self.root / "node/target/release/neb-miner-metal"
        miner.parent.mkdir(parents=True)
        miner.touch(mode=0o700)
        script = (ROOT / "start-neb.command").read_text()
        for command in ("/usr/bin/pgrep", "/usr/sbin/lsof", "/bin/ps", "/usr/bin/osascript"):
            stub = self.root / Path(command).name
            stub.write_text(STUB)
            stub.chmod(0o700)
            script = script.replace(command, str(stub))
        self.launcher.write_text(script)

    def launch(self, *args):
        return subprocess.run(["zsh", str(self.launcher), *args], env=self.env, capture_output=True,
                              text=True, timeout=8)

    def terminals(self):
        return [json.loads(line) for line in self.transcript.read_text().splitlines()] if self.transcript.exists() else []

    def running(self, worker=WORKER, pools=None, strategy="LowestStratumLatency"):
        log = self.root / "build/events.jsonl"
        record = dict(event="start", worker=worker)
        if pools is not None:
            record.update(pool_endpoints=pools, pool_strategy=strategy)
        log.write_text(json.dumps(record) + "\n")
        self.env.update(FAKE_ACTIVE_LOG=str(log),
                        FAKE_PS=f"python3 {self.root}/tools/test_metal_stratum.py --pool {EU} --worker {worker}")

    def assert_worker_pools(self, endpoints, strategy):
        worker, dashboard = self.terminals()
        self.assertEqual([worker[i+1] for i, arg in enumerate(worker) if arg == "--pool"], endpoints)
        self.assertEqual(worker[worker.index("--pool-strategy")+1], strategy)
        return dashboard

    def test_missing_file_pins_default_pplns_endpoint(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        dashboard = self.assert_worker_pools([EU], "LowestTCPLatency")
        self.assertIn("--suprnova-stats", dashboard)
        self.assertNotIn("--trace-tess-shares", self.terminals()[0])
        self.assertNotIn("NEB_COMBINED_PAIRS=1", self.terminals()[0])

    def test_single_pplns_template_uses_default_host_with_triples(self):
        self.pool_file.write_text(f"{US}\n")
        result = self.launch("--combined-triples", "--sky-threads", "4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_worker_pools([EU], "LowestTCPLatency")

    def test_explicit_strategy_restores_regional_selection(self):
        result = self.launch("--pool-strategy", "LowestTCPLatency")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_worker_pools([f"stratum+tcp://{host}:7804" for host in SUPRNOVA_HOSTS], "LowestTCPLatency")

    def test_explicit_strategy_expands_saved_template(self):
        self.pool_file.write_text(f"{EU}\n")
        result = self.launch("--pool-strategy", "LowestStratumLatency")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_worker_pools([f"stratum+tcp://{host}:7804" for host in SUPRNOVA_HOSTS], "LowestStratumLatency")

    def test_default_does_not_change_saved_tls_or_solo(self):
        self.pool_file.write_text("stratum+ssl://neb.suprnova.cc:7807\n")
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_worker_pools([f"stratum+ssl://{host}:7807" for host in SUPRNOVA_HOSTS], "LowestTCPLatency")

    def test_combined_pairs_are_opt_in_and_reach_only_the_worker(self):
        result = self.launch("--combined-pairs", "--sky", "http://localhost", "--sky-threads", "4")
        self.assertEqual(result.returncode, 0, result.stderr)
        worker, dashboard = self.terminals()
        self.assertEqual(worker[worker.index("/usr/bin/env") + 1], "NEB_COMBINED_PAIRS=1")
        self.assertIn("--selective", worker)
        self.assertEqual(worker[worker.index("--sky-threads") + 1], "4")
        self.assertNotIn("NEB_COMBINED_PAIRS=1", dashboard)

    def test_triples_without_trial_do_not_pause_another_worker(self):
        result = self.launch("--combined-triples", "--sky", "http://localhost", "--sky-threads", "4")
        self.assertEqual(result.returncode, 0, result.stderr)
        worker, dashboard = self.terminals()
        self.assertIn("NEB_COMBINED_PAIRS=1", worker)
        self.assertIn("NEB_CACHE_EXPERIMENT=triples", worker)
        self.assertNotIn("--thermal-helpers", worker)
        self.assertNotIn("NEB_METAL_KEPLER_BITMAP=1", worker)
        self.assertEqual(worker[worker.index("--duration") + 1], "86400")
        self.assertEqual(worker[worker.index("--sky-threads") + 1], "4")
        self.assertNotIn("--trial-baseline-log", worker)
        self.assertNotIn("NEB_CACHE_EXPERIMENT=triples", dashboard)

    def test_kepler_bitmap_requires_triples_and_reaches_the_worker_with_sky(self):
        for args in ([], ["--combined-pairs"], ["--combined-triples", "--combined-pairs"]):
            result = self.launch("--kepler-bitmap", *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--kepler-bitmap requires --combined-triples", result.stderr)
        self.assertEqual(self.terminals(), [])
        for args in (["--combined-triples", "--kepler-bitmap"], ["--kepler-bitmap", "--trial-30m"]):
            result = self.launch(*args, "--thermal-helpers", "--sky", "http://localhost", "--sky-threads", "4")
            self.assertEqual(result.returncode, 0, result.stderr)
            worker, dashboard = self.terminals()[-2:]
            flag = "NEB_METAL_KEPLER_BITMAP=1"
            self.assertLess(worker.index("/usr/bin/env"), worker.index(flag))
            self.assertLess(worker.index(flag), worker.index("-u"))
            self.assertIn("NEB_CACHE_EXPERIMENT=triples", worker)
            self.assertIn("--thermal-helpers", worker)
            self.assertEqual(worker[worker.index("--sky-threads") + 1], "4")
            self.assertNotIn(flag, dashboard)

    def test_thermal_helpers_require_triples_and_only_reach_supervisor(self):
        for args in ([], ["--combined-pairs"]):
            result = self.launch("--thermal-helpers", *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires --combined-triples", result.stderr)
        for option in ("--combined-triples", "--trial-30m"):
            run = self.launch("--thermal-helpers", option)
            self.assertEqual(run.returncode, 0, run.stderr)
            worker, dashboard = self.terminals()[-2:]
            self.assertIn("--thermal-helpers", worker)
            self.assertNotIn("--thermal-helpers", dashboard)

    def test_pair_request_does_not_silently_attach_to_existing_worker(self):
        self.running(pools=[EU])
        result = self.launch("--combined-pairs")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already running", result.stderr)
        self.assertEqual(self.terminals(), [])

    def test_standalone_trial_without_sky(self):
        run = self.launch("--trial-30m")
        self.assertEqual(run.returncode, 0, run.stderr)
        worker, _ = self.terminals()
        self.assertIn("NEB_CACHE_EXPERIMENT=triples", worker)
        self.assertEqual(worker[worker.index("--duration") + 1], "1800")
        self.assertNotIn("--trial-baseline-log", worker)
        self.assertNotIn("--sky", worker)

    def test_standalone_trial_refuses_another_supervisor(self):
        self.running()
        run = self.launch("--trial-30m")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("supervisor is active", run.stderr)
        self.assertEqual(self.terminals(), [])

    def test_stopped_baseline_runs_standalone_without_touching_old_log(self):
        log = self.root / "pool-stopped/events.jsonl"
        log.parent.mkdir()
        log.write_text('{"event":"summary"}\n')
        run = self.launch("--trial-30m", str(log))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("standalone trial", run.stdout)
        worker, _ = self.terminals()
        self.assertEqual(worker[worker.index("--duration") + 1], "1800")
        self.assertIn("NEB_CACHE_EXPERIMENT=triples", worker)
        self.assertNotIn("--trial-baseline-log", worker)
        self.assertNotIn("--sky", worker)
        self.assertEqual(log.read_text(), '{"event":"summary"}\n')
        self.assertFalse((log.parent / "PAUSE").exists())

    def test_missing_baseline_runs_standalone_only_when_idle(self):
        log = self.root / "pool-gone/events.jsonl"
        self.running()
        run = self.launch("--trial-30m", str(log))
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(self.terminals(), [])
        self.env.pop("FAKE_ACTIVE_LOG")
        run = self.launch("--trial-30m", str(log))
        self.assertEqual(run.returncode, 0, run.stderr)
        worker, _ = self.terminals()
        self.assertNotIn("--trial-baseline-log", worker)

    def test_trial_does_not_assume_idle_when_process_check_fails(self):
        log = self.root / "events.jsonl"
        log.write_text("{}\n")
        self.env["FAKE_PGREP_ERROR"] = "1"
        run = self.launch("--trial-30m", str(log))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Could not check", run.stderr)
        self.assertEqual(self.terminals(), [])

    def test_trial_owns_duration_and_passes_explicit_baseline(self):
        log = self.root / "other/build/pool-active/events.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text('{"event":"miner_started","pid":1234}\n')
        self.env["FAKE_ACTIVE_LOG"] = str(log)
        run = self.launch("--trial-30m", str(log), "--sky", "http://localhost", "--sky-threads", "4")
        self.assertEqual(run.returncode, 0, run.stderr)
        worker, dashboard = self.terminals()
        self.assertIn("NEB_COMBINED_PAIRS=1", worker)
        self.assertIn("NEB_CACHE_EXPERIMENT=triples", worker)
        self.assertEqual(worker[worker.index("--duration")+1], "1800")
        self.assertEqual(worker[worker.index("--trial-baseline-log")+1], str(log))
        self.assertEqual(worker[worker.index("--sky-threads")+1], "4")
        self.assertNotIn("NEB_CACHE_EXPERIMENT=triples", dashboard)

    def test_trace_flag_passes_to_logged_worker(self):
        result = self.launch("--trace-tess-shares", "--pool", EU)
        self.assertEqual(result.returncode, 0, result.stderr)
        worker, dashboard = self.terminals()
        self.assertIn("--trace-tess-shares", worker)
        self.assertIn("--log", worker)
        self.assertNotIn("--trace-tess-shares", dashboard)

    def test_official_file_template_preserves_tls_and_solo(self):
        self.pool_file.write_text("stratum+ssl://stratum-ca.suprnova.cc:7807\n")
        result = self.launch("--pool-strategy", "LeastBusy")
        self.assertEqual(result.returncode, 0, result.stderr)
        dashboard = self.assert_worker_pools([f"stratum+ssl://{host}:7807" for host in SUPRNOVA_HOSTS], "LeastBusy")
        self.assertIn("--suprnova-stats", dashboard)

    def test_explicit_pool_overrides_file_and_pins(self):
        self.pool_file.write_text("incorrect config\n")
        result = self.launch("--pool", US)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_worker_pools([US], "LowestTCPLatency")

    def test_mixed_custom_and_official_file_disables_stats(self):
        self.pool_file.write_text(f"{US}\n\n  {CUSTOM}\n")
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        dashboard = self.assert_worker_pools([US, CUSTOM], "LowestTCPLatency")
        self.assertNotIn("--suprnova-stats", dashboard)

    def test_invalid_config_fails_before_opening_terminal(self):
        result = self.launch("--pool", "stratum+ssl://neb.suprnova.cc:7804")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("official Suprnova NEB ports", result.stderr)
        self.assertEqual(self.terminals(), [])

    def test_changes_to_running_strategy_are_rejected(self):
        self.running(pools=[EU])
        result = self.launch("--pool", EU, "--pool-strategy", "LeastBusy")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already running with different pool options", result.stderr)
        self.assertEqual(self.terminals(), [])

    def test_matching_running_session_reattaches_without_launching_worker(self):
        self.running(pools=[EU, CUSTOM])
        result = self.launch("--pool", EU, "--pool", CUSTOM)
        self.assertEqual(result.returncode, 0, result.stderr)
        dashboard, = self.terminals()
        self.assertIn("metal_tui.py", Path(dashboard[2]).name)
        self.assertNotIn("--suprnova-stats", dashboard)

    def test_legacy_worker_reattaches_to_file_pool_and_keeps_worker_stats_scoped(self):
        self.pool_file.write_text(f"{EU}\n")
        self.running(worker="other-worker")
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        dashboard, = self.terminals()
        self.assertNotIn("--suprnova-stats", dashboard)
