import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from uai import state


class AtomicStateTests(unittest.TestCase):
    def test_concurrent_saves_use_independent_temporary_files(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            barrier = threading.Barrier(2)
            replace = os.replace

            def simultaneous_replace(source, destination):
                barrier.wait(timeout=5)
                replace(source, destination)

            values = [{"writer": 1, "pulled": ["one"]}, {"writer": 2, "pulled": ["two"]}]
            with mock.patch.object(state.os, "replace", side_effect=simultaneous_replace):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(state.save, values))
            self.assertIn(json.loads(state.path().read_text()), values)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["state.json"])

    def test_failed_replace_preserves_state_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            state.save({"pulled": ["original"]})
            with mock.patch.object(state.os, "replace", side_effect=OSError("disk unavailable")):
                with self.assertRaises(OSError):
                    state.save({"pulled": ["replacement"]})
            self.assertEqual(state.load()["pulled"], ["original"])
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["state.json"])

    @unittest.skipIf(os.name == "nt", "POSIX mode bits")
    def test_state_is_private_even_in_an_existing_custom_home(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            state.save({"my_ai": {"ref": "example"}})
            self.assertEqual(state.path().stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
