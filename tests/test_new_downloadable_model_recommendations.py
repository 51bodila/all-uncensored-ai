import unittest
from uai import fit
from uai.models import Model

class DownloadablePickTests(unittest.TestCase):
    def models(self):
        return [Model(id='ghost',name='Ghost',quants={'Q4_K_M':2},ugi=99,natint=99), Model(id='valid',name='Valid',hf_repo='o/valid',quants={'Q4_K_M':2},ugi=10,natint=10)]
    def test_pick_and_backups_have_real_download_sources(self):
        result=fit.pick(self.models(),{'mode':'cpu','budget_gb':8})
        self.assertEqual(result['pick']['model'].id,'valid')
        self.assertTrue(all(e['model'].hf_repo for e in result['backups']))
    def test_alternatives_do_not_recommend_an_uninstallable_entry(self):
        self.assertEqual(fit.closest_fit(None,self.models(),{'mode':'cpu','budget_gb':8})['model'].id,'valid')
    def test_no_source_does_not_become_an_install_recommendation(self):
        self.assertIsNone(fit.pick(self.models()[:1],{'mode':'cpu','budget_gb':8})['pick'])
