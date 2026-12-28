import unittest
from uai import fit
from uai.models import Model

class QuantFallbackTests(unittest.TestCase):
    def test_non_ladder_quant_remains_available_when_ladder_cannot_fit(self):
        m=Model(id='m',name='M',quants={'Q4_K_M':6,'IQ4_XS':5.5})
        self.assertEqual(fit.best_quant(m,{'mode':'cpu','budget_gb':7}),('IQ4_XS',5.5,'fits'))
    def test_fully_fitting_fallback_beats_ladder_cpu_spill(self):
        m=Model(id='m',name='M',quants={'Q4_K_M':6,'IQ4_XS':5.5})
        self.assertEqual(fit.best_quant(m,{'mode':'gpu','budget_gb':7,'vram_gb':7,'ram_gb':16})[0],'IQ4_XS')
    def test_existing_ladder_priority_is_unchanged(self):
        m=Model(id='m',name='M',quants={'Q4_K_M':6,'Q8_0':7,'IQ4_XS':5.5})
        self.assertEqual(fit.best_quant(m,{'mode':'cpu','budget_gb':10})[0],'Q4_K_M')
