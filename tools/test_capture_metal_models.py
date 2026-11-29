"""Offline tests for private Metal replay capture."""
from decimal import Decimal
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from capture_metal_models import captured_job, save_capture, subscription
from test_metal_stratum import job_frame


class CaptureTests(unittest.TestCase):
    def test_frame_matches_miner_bridge(self):
        prefix = b"\x01" * 8
        tag = b"\x02" * 7
        job = [
            "fixture", "03" * 32, "0405", "0607", ["08" * 32], "1", "10000001",
            "65", True, 100, "09" * 32, 0, "2", "0a" * 32, "cc",
        ]
        with patch("capture_metal_models.secrets.token_bytes", return_value=tag):
            frame = captured_job(job, subscription([[], prefix.hex(), 8]), Decimal(32))
        self.assertEqual(frame, job_frame(1, job, prefix + tag, 1, Decimal(32)))

    def test_private_job_and_matching_weights_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            weights = ("model", b"weights")
            save_capture(dest, 0, weights, 100, b"private fixture")
            job = dest / "slot-0.job"
            self.assertEqual(stat.S_IMODE(job.stat().st_mode), 0o600)
            self.assertEqual(job.read_bytes(), b"private fixture")
            with self.assertRaises(FileExistsError):
                save_capture(dest, 0, ("new", b"new"), 101, b"replacement")
            with self.assertRaises(FileExistsError):
                save_capture(dest, 0, ("new", b"new"), 101)
            self.assertEqual((dest / "slot-0.bin").read_bytes(), b"weights")

    def test_conflicting_weights_do_not_leave_a_private_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            save_capture(dest, 1, ("public", b"original"), 100)
            with self.assertRaises(FileExistsError):
                save_capture(dest, 1, ("new", b"new"), 101, b"private fixture")
            self.assertFalse((dest / "slot-1.job").exists())
            self.assertEqual((dest / "slot-1.bin").read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
