import unittest
from unittest import mock
from test_features_update_models import um

class FoundationClassificationTests(unittest.TestCase):
    def test_high_answer_foundations_are_not_added_as_uncensored(self):
        row={'repo':'Qwen/Foundation-7B','link':'qwen/foundation-7b','name':'Foundation-7B','author':'Qwen','ugi':40,'natint':60,'w10':9,'total':7,'active':7,'foundation':True,'thinking':False,'release':None}
        item={'id':'quant/Foundation-7B-GGUF','tags':['base_model:quantized:Qwen/Foundation-7B'],'downloads':100000,'pipeline_tag':'text-generation'}
        info={'siblings':[{'rfilename':'model.Q4_K_M.gguf','size':4_000_000_000}],'tags':item['tags']}
        with mock.patch.object(um,'search_pool',return_value={item['id']:item}), mock.patch.object(um,'lookup_scored',return_value={}), mock.patch.object(um,'fetch_json',return_value=info) as fetch:
            result=um.find_new([], [row], None)
        self.assertEqual(result,[])
        fetch.assert_not_called()
