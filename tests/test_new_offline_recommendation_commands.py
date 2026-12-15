import io,json
import unittest
from contextlib import redirect_stdout
from unittest import mock
from uai import cli,phone,fit,kv
from uai.models import Model

class OfflineCommandsTests(unittest.TestCase):
    def test_fit_offline_never_fetches_unknown_repo_metadata(self):
        args=cli.parse_args(['fit','o/unknown','--offline','--json'])
        out=io.StringIO()
        with mock.patch.object(fit,'hf_lookup',side_effect=AssertionError('network')),redirect_stdout(out): cli.cmd_fit(args,{'mode':'cpu','budget_gb':8},[],'fixture')
        self.assertEqual(json.loads(out.getvalue())['label'],'unknown')
    def test_pick_offline_uses_cached_catalog_without_header_fetches(self):
        args=cli.parse_args(['pick','--kind','uncensored','--offline','--json'])
        m=Model(id='m',name='M',hf_repo='o/m',quants={'Q4_K_M':2})
        with mock.patch.object(kv,'lookup',side_effect=AssertionError('network')),redirect_stdout(io.StringIO()): self.assertEqual(cli.cmd_pick(args,{'mode':'cpu','budget_gb':8},[m],'fixture'),0)
    def test_phone_and_table_offline_never_fetch_filenames(self):
        m=Model(id='m',name='M',device='phone',hf_repo='o/m',quants={'Q4_K_M':1})
        for extra in ([],['--table']):
            args=cli.parse_args(['phone','8','--offline','--json']+extra)
            with mock.patch.object(phone,'hf_files',side_effect=AssertionError('network')),redirect_stdout(io.StringIO()): self.assertEqual(phone.cmd(args,{},[m]),0)
