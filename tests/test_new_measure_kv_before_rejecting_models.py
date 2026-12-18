import unittest
from unittest import mock
from uai import fit,kv
from uai.models import Model

class PrefetchTests(unittest.TestCase):
    def setUp(self): kv.reset_cache({})
    def tearDown(self): kv.reset_cache(None)
    def model(self,name='border',size=8.6,score=50):
        return Model(id=name,name=name,hf_repo='o/'+name,quants={'Q4_K_M':size},ugi=score,natint=score)
    def measured(self,m,q):
        kv._cache[kv._key(m,q)]=[100,0]
        return (100,0)
    def test_measurement_can_recover_an_empty_estimated_fit_pool(self):
        m=self.model()
        with mock.patch.object(kv,'lookup',side_effect=self.measured) as lookup:
            result=fit.pick([m],{'mode':'cpu','budget_gb':10},online=True)
        self.assertIs(result['pick']['model'],m)
        lookup.assert_called_once()
    def test_unscored_models_can_use_real_architecture_costs(self):
        m=self.model(size=2,score=None)
        with mock.patch.object(kv,'lookup',side_effect=self.measured) as lookup:
            fit.pick([m],{'mode':'cpu','budget_gb':10},online=True)
        lookup.assert_called_once()
        self.assertTrue(kv.is_known(m,'Q4_K_M'))
    def test_failed_first_batch_does_not_skip_remaining_candidates(self):
        ms=[self.model(str(i),2,100-i) for i in range(7)]
        seen=[]
        def lookup(m,q):
            seen.append(m.id)
            if m.id=='6': return self.measured(m,q)
            kv._failed.add((m.hf_repo.lower(),q))
            return None
        with mock.patch.object(kv,'lookup',side_effect=lookup): fit.pick(ms,{'mode':'cpu','budget_gb':10},online=True)
        self.assertIn('6',seen)
        self.assertEqual(len(seen),7)
