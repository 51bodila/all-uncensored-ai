import tempfile
import unittest
from pathlib import Path
from unittest import mock

from uai import ollama, state


class ServerLogLifetimeTests(unittest.TestCase):
    def test_parent_closes_its_log_handle_after_successful_spawn(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            with mock.patch.object(ollama.subprocess, "Popen") as spawn:
                ollama._spawn_serve("ollama", "Linux")
                handle = spawn.call_args.kwargs["stdout"]
            self.assertTrue(handle.closed)

    def test_failed_spawn_also_closes_the_log_handle(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            with mock.patch.object(ollama.subprocess, "Popen", side_effect=OSError("could not spawn")) as spawn:
                with self.assertRaises(OSError):
                    ollama._spawn_serve("ollama", "Windows")
                handle = spawn.call_args.kwargs["stdout"]
            self.assertTrue(handle.closed)


if __name__ == "__main__":
    unittest.main()
