import unittest
from uai import phone


class ExplicitPhoneRamTests(unittest.TestCase):
    def test_invalid_explicit_ram_does_not_bypass_bounds_or_use_the_default(self):
        for query in ("iPhone 15 Pro RAM 0", "iPhone 15 Pro 999 GB RAM", "Android RAM 999", "Android 0 GB RAM"):
            with self.subTest(query=query):
                self.assertIsNone(phone.parse_query(query)["ram_gb"])

    def test_valid_override_and_table_memory_are_preserved(self):
        self.assertEqual(phone.parse_query("iPhone 15 Pro RAM 12")["ram_gb"], 12)
        self.assertEqual(phone.parse_query("iPhone 15 Pro")["ram_gb"], 8)
        self.assertEqual(phone.parse_query("Android RAM 16")["ram_gb"], 16)
        self.assertEqual(phone.parse_query("8 GB android")["ram_gb"], 8)


if __name__ == "__main__":
    unittest.main()
