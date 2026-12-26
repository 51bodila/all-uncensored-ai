import unittest
from unittest import mock
from test_features_update_models import um,existing

class PairIdentityTests(unittest.TestCase):
    def test_new_pairs_use_final_unique_ids(self):
        old=existing('Older','o/older',id='shared',kind='original',base='Older')
        original=existing('Newer','o/newer',id='shared',kind='original',base='Newer')
        derived=existing('Derived','o/derived',id='derived',kind='uncensored',base='Newer')
        doc={'models':[old]}
        with mock.patch.object(um,'fetch',return_value=b'csv'), mock.patch.object(um,'parse_ugi_csv',return_value=[{}]*100), mock.patch.object(um,'refresh_scores',return_value=0), mock.patch.object(um,'find_new',return_value=[derived]), mock.patch.object(um,'find_originals',return_value=[original]):
            um.grow(doc,lambda repos:set(),[])
        self.assertNotEqual(old['id'],original['id'])
        self.assertEqual(derived['pair'],original['id'])
        by_id={m['id']:m for m in doc['models']}
        self.assertEqual(by_id[derived['pair']]['base'],derived['base'])
