import re
import unittest
from test_features_update_models import um
from uai import phone

class PhoneHintTests(unittest.TestCase):
    def test_hints_meet_the_stricter_supported_phone_budget(self):
        for size,want in [(1.8,4),(2,6),(2.6,6),(4.5,12),(5.5,16),(8,24)]:
            with self.subTest(size=size):
                ram=int(re.search(r'with (\d+) GB',um.phone_fit(size)).group(1))
                self.assertEqual(ram,want)
                self.assertGreaterEqual(phone.model_budget(ram,'ios'),size)
                self.assertGreaterEqual(phone.model_budget(ram,'android'),size)
