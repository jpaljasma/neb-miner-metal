"""Exercise the local trial guard without a miner, GPU, or pool."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import metal_trial


class TrialGuard(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="pool-")
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "events.jsonl"
        self.log.write_text(json.dumps({"event": "miner_started", "pid": 1234}) + "\n")
        self.pause = self.log.parent / "PAUSE"
        self.labels = []

    async def check(self, path, offset, predicate, seconds):
        if seconds == 32:
            self.assertTrue(self.pause.is_file())
            self.assertFalse(predicate([dict(event="paused")]))
            self.assertFalse(predicate([dict(event="miner_reaped", pid=987), dict(event="paused")]))
            self.assertTrue(predicate([dict(event="miner_reaped", pid=1234), dict(event="paused")]))
        else:
            self.assertFalse(self.pause.exists())
            rows = [dict(event=e) for e in ("resuming", "miner_started", "authorized", "job")]
            rows += [dict(event="sample", attempts=i, mismatches=0, fallbacks=0) for i in (9, 19)]
            self.assertTrue(predicate(rows))
            rows[-1]["fallbacks"] = 1
            self.assertFalse(predicate(rows))

    async def test_finished_or_reaped_worker_never_gets_a_pause(self):
        for event in ("miner_reaped", "summary", "start"):
            with self.subTest(event=event):
                with self.log.open("a") as stream:
                    print(json.dumps(dict(event=event, pid=1234)), file=stream)
                with patch("metal_trial.os.kill") as probe, self.assertRaisesRegex(RuntimeError, "without a log"):
                    async with metal_trial.timed_trial(self.log, self.labels.append):
                        self.fail("must not run")
                probe.assert_not_called()
                self.assertFalse(self.pause.exists())

    async def test_worker_exited_before_pid_check(self):
        with patch("metal_trial.os.kill", side_effect=ProcessLookupError()), \
                self.assertRaisesRegex(RuntimeError, "without a log"):
            async with metal_trial.timed_trial(self.log, self.labels.append):
                self.fail("must not run")
        self.assertFalse(self.pause.exists())

    async def test_trial_failure_restores_original(self):
        with patch("metal_trial.os.kill", side_effect=[None, ProcessLookupError()]), \
                patch("metal_trial.wait_until", self.check):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                async with metal_trial.timed_trial(self.log, self.labels.append):
                    self.assertTrue(self.pause.is_file())
                    raise RuntimeError("test failure")
        self.assertFalse(self.pause.exists())
        self.assertEqual(self.labels, ["baseline_paused", "baseline_released", "baseline_work_verified"])

    async def test_does_not_remove_another_pause(self):
        self.pause.write_text("other")
        with patch("metal_trial.os.kill"), self.assertRaises(FileExistsError):
            async with metal_trial.timed_trial(self.log, self.labels.append):
                self.fail("must not run")
        self.assertEqual(self.pause.read_text(), "other")

    async def test_pause_replaced_during_trial(self):
        with patch("metal_trial.os.kill", side_effect=[None, ProcessLookupError()]), \
                patch("metal_trial.wait_until", self.check):
            async with metal_trial.timed_trial(self.log, self.labels.append):
                self.pause.write_text("other")
        self.assertEqual(self.pause.read_text(), "other")
        self.assertEqual(self.labels, ["baseline_paused"])

    async def test_no_pid_exit_prevents_competing_worker(self):
        with patch("metal_trial.os.kill"), patch("metal_trial.wait_until", self.check), \
                self.assertRaisesRegex(RuntimeError, "still present"):
            async with metal_trial.timed_trial(self.log, self.labels.append):
                self.fail("must not run")
        self.assertFalse(self.pause.exists())
