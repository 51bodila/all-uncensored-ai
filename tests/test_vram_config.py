import unittest

from uai.detect import detect
from uai.cli import parse_args


class TestConfigurableVRAM(unittest.TestCase):

    def test_default_reservation(self):
        hw = detect("rtx3060")
        self.assertEqual(hw["budget_gb"], 11.0)

    def test_full_vram(self):
        hw = detect("rtx3060", vram_reserve=0)
        self.assertEqual(hw["budget_gb"], 12.0)
        self.assertEqual(hw["vram_reserved_gb"], 0)

    def test_custom_reservation(self):
        hw = detect("rtx3060", vram_reserve=0.5)
        self.assertEqual(hw["budget_gb"], 11.5)

    def test_excessive_reservation(self):
        hw = detect("rtx3060", vram_reserve=20)
        self.assertEqual(hw["budget_gb"], 0)

    def test_invalid_reservation(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    detect("rtx3060", vram_reserve=value)

    def test_cpu_unchanged(self):
        original = detect("laptop-16gb")
        modified = detect("laptop-16gb", vram_reserve=0)
        self.assertEqual(original, modified)

    def test_apple_unchanged(self):
        original = detect("mac-16gb")
        modified = detect("mac-16gb", vram_reserve=0)
        self.assertEqual(original, modified)

    def test_cli_default(self):
        self.assertIsNone(parse_args(["detect"]).vram_reserve)

    def test_cli_full_vram(self):
        self.assertEqual(
            parse_args(["detect", "--full-vram"]).vram_reserve, 0
        )

    def test_cli_custom_reservation(self):
        self.assertEqual(
            parse_args(["detect", "--vram-reserve", "0.5"]).vram_reserve,
            0.5
        )

    def test_cli_global_option(self):
        self.assertEqual(
            parse_args(["--vram-reserve", "0.5", "detect"]).vram_reserve,
            0.5
        )

    def test_cli_invalid_values(self):
        for value in ("-1", "nan", "inf", "abc"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit):
                    parse_args(["detect", "--vram-reserve", value])

    def test_cli_conflicting_options(self):
        with self.assertRaises(SystemExit):
            parse_args([
                "detect", "--full-vram", "--vram-reserve", "0.5"
            ])


class TestCrossCommandVRAMConflicts(unittest.TestCase):

    def test_full_before_custom_after(self):
        with self.assertRaises(SystemExit):
            parse_args([
                "--full-vram", "detect",
                "--vram-reserve", "0.5"
            ])

    def test_custom_before_full_after(self):
        with self.assertRaises(SystemExit):
            parse_args([
                "--vram-reserve", "0.5",
                "detect", "--full-vram"
            ])

    def test_equals_syntax_conflict(self):
        with self.assertRaises(SystemExit):
            parse_args([
                "--full-vram", "detect",
                "--vram-reserve=0.5"
            ])

    def test_abbreviated_conflicts(self):
        for argv in (["--full-v", "detect", "--vram-reserve", "0.5"],
                     ["--vram-reserve=0", "detect", "--full-v"],
                     ["--full-vram", "detect", "--vram-res=1"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                parse_args(argv)
            self.assertEqual(error.exception.code, 2)

    def test_abbreviated_full_vram(self):
        self.assertEqual(parse_args(["--full-v", "detect"]).vram_reserve, 0.0)

    def test_literal_option_in_query(self):
        args = parse_args(["--full-vram", "fit", "--", "--vram-reserve=1"])
        self.assertEqual(args.query, ["--vram-reserve=1"])


if __name__ == "__main__":
    unittest.main()
