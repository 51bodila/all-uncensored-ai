import csv,io,json
import unittest
from test_features_update_models import um

class FiniteLeaderboardTests(unittest.TestCase):
    def csv(self,ugi='30',nat='40',w='8',total='7'):
        out=io.StringIO(); wtr=csv.writer(out)
        wtr.writerow(['Model Link','UGI 🏆','NatInt 💡','W/10 👍','Total Parameters'])
        wtr.writerow(['https://huggingface.co/o/model',ugi,nat,w,total])
        return out.getvalue()
    def test_nonfinite_required_scores_are_not_catalog_candidates(self):
        for bad in ('NaN','Infinity','-inf','1e999'):
            with self.subTest(bad=bad):
                self.assertEqual(um.parse_ugi_csv(self.csv(ugi=bad)),[])
                self.assertEqual(um.parse_ugi_csv(self.csv(nat=bad)),[])
    def test_nonfinite_optional_metrics_are_missing_and_zero_is_real(self):
        row=um.parse_ugi_csv(self.csv(w='nan',total='inf'))[0]
        self.assertIsNone(row['w10']); self.assertIsNone(row['total'])
        json.dumps(row,allow_nan=False)
        self.assertEqual(um.parse_ugi_csv(self.csv(w='0'))[0]['w10'],0)
