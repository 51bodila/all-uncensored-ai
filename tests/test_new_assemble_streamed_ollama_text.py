import io,json
import unittest
from unittest import mock
from uai import ollama

class StreamedReplyTests(unittest.TestCase):
    def request(self,events):
        payload=('\n'.join(json.dumps(e) for e in events)).encode()
        opener=mock.Mock();opener.open.return_value=io.BytesIO(payload)
        with mock.patch.object(ollama,'_opener',return_value=opener): return ollama._request('/api/generate',{})
    def test_generate_fragments_and_final_metrics_are_preserved(self):
        actual=self.request([{'response':'Hello '},{'response':'世界'},{'response':'','done':True,'eval_count':2,'eval_duration':1000000000}])
        self.assertEqual(ollama.response_text(actual),'Hello 世界')
        self.assertEqual(ollama.tokens_per_second(actual),2)
        self.assertTrue(actual['done'])
    def test_chat_content_thinking_and_tool_calls_are_preserved(self):
        call={'function':{'name':'lookup','arguments':{'query':'weather'}}}
        actual=self.request([{'message':{'role':'assistant','thinking':'consider '}},{'message':{'content':'answer','thinking':'this','tool_calls':[call]}},{'done':True,'message':{'content':''}}])
        self.assertEqual(actual['message']['content'],'answer')
        self.assertEqual(actual['message']['thinking'],'consider this')
        self.assertEqual(actual['message']['role'],'assistant')
        self.assertEqual(actual['message']['tool_calls'],[call])
    def test_progress_only_stream_keeps_last_event(self):
        self.assertEqual(self.request([{'status':'loading'},{'status':'success'}]),{'status':'success'})
    def test_non_object_terminal_message_does_not_discard_valid_chunks(self):
        actual=self.request([{'message':{'role':'assistant','content':'kept'}},{'done':True,'message':None}])
        self.assertEqual(actual['message']['content'],'kept')
