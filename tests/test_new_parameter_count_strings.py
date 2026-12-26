import unittest
from uai import models,kv

class ParameterStringTests(unittest.TestCase):
    def test_overflowing_numeric_strings_are_not_parameter_counts(self):
        self.assertIsNone(models._params('1e999'))

    def test_raw_count_strings_match_numeric_counts(self):
        for value,want in [('9000000000',9),('1.5e9',1.5),('70',70),('1.5B',1.5),('8x7B',56)]:
            with self.subTest(value=value):
                model=models.normalize([{'name':'Fixture','repo':'o/model','params':value}])[0]
                self.assertEqual(model.params_b,want)
                self.assertEqual(kv.estimate(model),int(16*want*1024))
