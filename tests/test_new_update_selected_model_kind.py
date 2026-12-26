import io
import unittest
from contextlib import redirect_stdout, redirect_stderr
from types import SimpleNamespace
from unittest import mock
from uai import update
from uai.models import Model

class UpdateKindTests(unittest.TestCase):
    def test_switch_keeps_the_original_kind_shown_in_the_plan(self):
        old = Model(id='old', name='Old', kind='original', hf_repo='o/old', quants={'Q4_K_M': 2}, ugi=1, natint=1)
        new = Model(id='new', name='New', kind='original', hf_repo='o/new', quants={'Q4_K_M': 2}, ugi=9, natint=9)
        alt = Model(id='alt', name='Alt', hf_repo='o/alt', quants={'Q4_K_M': 2}, ugi=99, natint=99)
        st = {'my_ai': {'ref': 'hf.co/o/old:Q4_K_M'}, 'model': {'id': 'old'}}
        with mock.patch.object(update, 'fetch', return_value=(b'[]', [old,new,alt], 'fixture')), mock.patch.object(update, 'save', return_value='unused.json'), mock.patch.object(update.models_mod, 'drop_missing', side_effect=lambda a,b:a), mock.patch.object(update.ollama, '_load_state', return_value=st), mock.patch.object(update.ui, 'ask_yes_no', return_value=True), mock.patch.object(update, 'switch', return_value=True) as switch, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = update.cmd(SimpleNamespace(json=False, yes=True, profile=None), {'mode':'cpu','budget_gb':10}, [])
        self.assertEqual(rc,0)
        self.assertEqual(switch.call_args.args[0][0].id,'new')
        self.assertEqual(switch.call_args.args[0][0].kind,'original')
