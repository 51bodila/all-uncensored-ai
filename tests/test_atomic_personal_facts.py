import os
import sys
import unittest
from contextlib import contextmanager
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import FeatureTest

from uai import me, modelfile


class AtomicPersonalFilesTests(FeatureTest):
    @contextmanager
    def interrupted_write(self):
        fdopen = os.fdopen

        @contextmanager
        def failing_stream(*args, **kwargs):
            with fdopen(*args, **kwargs) as stream:
                write = stream.write

                def partial_write(text):
                    write(text[:len(text) // 2])
                    stream.flush()
                    raise OSError("disk full")

                with mock.patch.object(stream, "write", side_effect=partial_write):
                    yield stream

        with mock.patch.object(os, "fdopen", side_effect=failing_stream):
            yield

    def test_interrupted_write_preserves_existing_modelfile(self):
        path = self.tmp / "Modelfile"
        path.write_text("previous complete model", encoding="utf-8")
        before = set(self.tmp.iterdir())
        with self.interrupted_write():
            with self.assertRaisesRegex(OSError, "disk full"):
                modelfile.write_private(path, "replacement")
        self.assertEqual(path.read_text(encoding="utf-8"), "previous complete model")
        self.assertEqual(set(self.tmp.iterdir()), before)

    def test_failed_replacement_preserves_existing_modelfile_and_cleans_temporary_file(self):
        path = self.tmp / "Modelfile"
        path.write_text("previous complete model", encoding="utf-8")
        before = set(self.tmp.iterdir())
        with mock.patch.object(modelfile.os, "replace", side_effect=PermissionError("file is busy")):
            with self.assertRaises(OSError):
                modelfile.write_private(path, "replacement")
        self.assertEqual(path.read_text(encoding="utf-8"), "previous complete model")
        self.assertEqual(set(self.tmp.iterdir()), before)

    def test_failed_fact_update_preserves_all_saved_facts(self):
        me.add_fact("I prefer short answers")
        before = set(modelfile.me_path().parent.iterdir())
        with self.interrupted_write():
            with self.assertRaisesRegex(OSError, "disk full"):
                me.add_fact("I write Python")
        self.assertEqual(modelfile.read_facts(), ["I prefer short answers"])
        self.assertEqual(set(modelfile.me_path().parent.iterdir()), before)

    def test_reader_sees_previous_file_until_complete_replacement(self):
        path = self.tmp / "Modelfile"
        path.write_text("previous", encoding="utf-8")
        observed = []
        replace = os.replace

        def publish(source, destination):
            observed.append(path.read_text(encoding="utf-8"))
            return replace(source, destination)

        with mock.patch.object(modelfile.os, "replace", side_effect=publish):
            modelfile.write_private(path, "complete replacement")
        self.assertEqual(observed, ["previous"])
        self.assertEqual(path.read_text(encoding="utf-8"), "complete replacement")


if __name__ == "__main__":
    unittest.main()
