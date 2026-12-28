import io
import unittest
from unittest import mock
from uai import kv
from test_kv import gguf

class HeaderCeilingTests(unittest.TestCase):
    def test_final_read_reaches_the_configured_ceiling(self):
        payload=gguf({'general.architecture':'llama'})
        ranges=[]
        def response(req, **kw):
            ranges.append(req.get_header('Range'))
            return io.BytesIO(payload)
        with mock.patch.object(kv,'FIRST_READ',16), mock.patch.object(kv,'MAX_READ',128), mock.patch.object(kv.urllib.request,'urlopen',side_effect=response):
            actual=kv._fetch_header('fixture/model','weights.gguf')
        self.assertEqual(actual,{'general.architecture':'llama'})
        self.assertEqual(ranges,['bytes=0-15','bytes=0-63','bytes=0-127'])
    def test_incomplete_header_stops_at_the_ceiling(self):
        reads=[]
        def response(req,**kw):
            reads.append(req.get_header('Range'))
            return io.BytesIO(b'x'*128)
        with mock.patch.object(kv,'FIRST_READ',16), mock.patch.object(kv,'MAX_READ',128), mock.patch.object(kv.urllib.request,'urlopen',side_effect=response), mock.patch.object(kv,'parse_gguf_metadata',side_effect=kv._Short):
            self.assertIsNone(kv._fetch_header('fixture/model','weights.gguf'))
        self.assertEqual(reads,['bytes=0-15','bytes=0-63','bytes=0-127'])
