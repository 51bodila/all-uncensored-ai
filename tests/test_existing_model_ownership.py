import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import FeatureTest

from uai import cli, ollama, remove, state


class ExistingModelOwnershipTests(FeatureTest):
    REF = "hf.co/test-org/existing-GGUF:Q4_K_M"

    def setUp(self):
        super().setUp()
        for name, value in (("exe", "/test/ollama"), ("start_server", True),
                            ("ensure_installed", True), ("server_up", True),
                            ("speed_test", 12.0)):
            patch = mock.patch.object(ollama, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(ollama.subprocess, "call", return_value=0)
        patch.start()
        self.addCleanup(patch.stop)

    def test_pulling_preexisting_model_does_not_make_it_removable(self):
        local_ref = self.REF.lower()
        with mock.patch.object(ollama, "list_local", return_value=[local_ref]):
            self.assertTrue(self.run_cmd(ollama.pull, self.REF, 4.0, True)[0])
        self.assertEqual(state.load()["pulled"], [])
        self.assertEqual(remove.plan(state.load(), [local_ref], False), [])

    def test_new_download_is_still_recorded(self):
        with mock.patch.object(ollama, "list_local", return_value=[]):
            self.assertTrue(self.run_cmd(ollama.pull, self.REF, 4.0, True)[0])
        self.assertEqual(state.load()["pulled"], [self.REF])
        self.assertEqual(remove.plan(state.load(), [self.REF], False)[0]["ref"], self.REF)

    def test_refresh_keeps_existing_uai_ownership(self):
        state.add_pulled(self.REF)
        with mock.patch.object(ollama, "list_local", return_value=[self.REF]):
            self.assertTrue(self.run_cmd(ollama.pull, self.REF, 4.0, True)[0])
        self.assertEqual(state.load()["pulled"], [self.REF])

    def test_install_pipeline_does_not_claim_preexisting_base_model(self):
        modelfile = types.SimpleNamespace(create_my_ai=mock.Mock(return_value=True))
        args = types.SimpleNamespace(yes=True)
        with mock.patch.object(ollama, "list_local", return_value=[self.REF]):
            result, _, _ = self.run_cmd(cli._pipeline, ollama, modelfile, self.REF, 4.0, 8192, args)
        self.assertEqual(result, (12.0, None))
        modelfile.create_my_ai.assert_called_once_with(self.REF, 8192)
        self.assertEqual(state.load()["pulled"], [])


if __name__ == "__main__":
    unittest.main()
