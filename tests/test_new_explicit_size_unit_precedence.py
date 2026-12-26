import unittest
from uai import models,fit

class ExplicitSizeUnitTests(unittest.TestCase):
    def test_explicit_gb_never_uses_the_unitless_mb_heuristic(self):
        for key in ('size_gb','gb','download_gb','file_size_gb'):
            with self.subTest(key=key):
                m=models.normalize([{'name':'Huge','repo':'o/huge',key:3000}])[0]
                self.assertEqual(m.quants,{'Q4_K_M':3000})
                self.assertEqual(fit.best_quant(m,{'mode':'cpu','budget_gb':8})[2],'no')
    def test_explicit_mb_bytes_and_unitless_legacy_sizes_still_work(self):
        self.assertEqual(models._gb(3000,'size_mb'),3)
        self.assertEqual(models._gb(3000000000,'size_bytes'),3)
        self.assertEqual(models._gb(3000,'size'),3)
