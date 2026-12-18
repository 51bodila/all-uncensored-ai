import datetime
import unittest
from unittest import mock

from scripts import update_models as updater


class OriginalOptionalAnswersTests(unittest.TestCase):
    def test_original_with_no_refusal_score_is_still_discovered(self):
        csv = ("Model Link,UGI \U0001F3C6,NatInt \U0001F4A1,W/10 \U0001F44D,Total Parameters,"
               "Is Foundation,Is Thinking Model,Release Date\n"
               "https://huggingface.co/Qwen/Origin-8B,30,40,,8,TRUE,false,12/01/2026\n")
        rows = updater.parse_ugi_csv(csv)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["w10"])
        repo = "quant/Origin-8B-GGUF"
        info = {"siblings": [{"rfilename": "Origin-8B.Q4_K_M.gguf", "size": 4_000_000_000}]}
        with mock.patch.object(updater, "lookup_scored", return_value={repo: {"downloads": 50000}}), \
                mock.patch.object(updater, "fetch_json", return_value=info):
            entries = updater.find_originals([], rows, None,
                                              now=datetime.datetime(2026, 12, 14,
                                                                    tzinfo=datetime.timezone.utc))
        self.assertEqual({e["platform"] for e in entries}, {"computer", "phone"})
        for entry in entries:
            self.assertIsNone(entry["answers"])
            self.assertIsNone(entry["w10"])
            self.assertEqual(entry["score"], 35.0)

    def test_measured_zero_is_preserved(self):
        row = {"repo": "Qwen/Origin-8B", "author": "Qwen", "name": "Origin-8B", "total": 8.0,
               "active": None, "thinking": False, "release": None, "ugi": 30.0,
               "natint": 40.0, "w10": 0.0}
        entries = updater.build_entries("quant/Origin-8B-GGUF", {}, row,
                                         {"Q4_K_M": (4_000_000_000, 1)}, False, kind="original")
        self.assertTrue(entries)
        self.assertTrue(all(e["answers"] == "0/10" and e["w10"] == 0.0 for e in entries))


if __name__ == "__main__":
    unittest.main()
