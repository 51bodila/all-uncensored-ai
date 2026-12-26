import io,json
import unittest
from contextlib import redirect_stdout
from unittest import mock
from uai import cli,phone
from uai.models import Model

class PhoneKindTests(unittest.TestCase):
    def models(self):
        return [Model(id=k,name=k,device='phone',kind=k,hf_repo='o/'+k,quants={'Q4_K_M':1},ugi=v,natint=v) for k,v in [('original',1),('uncensored',99)]]
    def test_kind_filters_the_pick_and_backups(self):
        self.assertEqual([e['model'].id for e in phone.choose(self.models(),4,kind='original')],['original'])
    def test_cli_and_table_forward_the_kind(self):
        args=cli.parse_args(['phone','8','--kind','original','--json'])
        out=io.StringIO()
        with mock.patch.object(phone,'known_file',return_value=None),redirect_stdout(out):
            self.assertEqual(phone.cmd(args,{},self.models()),0)
        self.assertEqual(json.loads(out.getvalue())['pick']['id'],'original')
        rows=phone.table(self.models(),online=False,ram_list=(8,),kind='original')
        self.assertTrue(all(r['pick']['id']=='original' for r in rows))
    def test_default_still_includes_both_kinds(self):
        self.assertEqual(len(phone.choose(self.models(),4)),2)
