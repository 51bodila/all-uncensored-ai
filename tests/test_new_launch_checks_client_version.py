import io,json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock
from uai import code,ollama

class ClientVersionTests(unittest.TestCase):
    def test_new_server_cannot_make_old_cli_support_launch(self):
        cli=SimpleNamespace(stdout='ollama version is 0.14.0',stderr='',returncode=0)
        out=io.StringIO()
        with mock.patch.object(ollama,'installed',return_value=True),mock.patch.object(ollama,'exe',return_value='/fixture/ollama'),mock.patch.object(ollama,'_request',return_value={'version':'0.99.0'}),mock.patch.object(ollama.subprocess,'run',return_value=cli),mock.patch.object(ollama,'start_server',return_value=True),mock.patch.object(ollama,'local_name',return_value='my-ai:latest'),mock.patch.object(ollama,'show',return_value={}),mock.patch.object(ollama,'_load_state',return_value={}),mock.patch.object(ollama,'update_hint',return_value='Update the client.'),mock.patch.object(code.shutil,'which',return_value='/fixture/codex'),redirect_stdout(out):
            rc=code.cmd(SimpleNamespace(json=True,tool='codex',model='my-ai'),{},[])
        self.assertEqual(rc,1)
        self.assertEqual(json.loads(out.getvalue())['ollama_version'],'0.14.0')
    def test_explicit_client_version_is_independent_of_server_version(self):
        cli=SimpleNamespace(stdout='ollama version is 0.15.2',stderr='',returncode=0)
        with mock.patch.object(ollama,'exe',return_value='/fixture/ollama'),mock.patch.object(ollama,'_request',return_value={'version':'0.14.0'}),mock.patch.object(ollama.subprocess,'run',return_value=cli):
            self.assertEqual(ollama.version(local=True),'0.15.2')
            self.assertEqual(ollama.version(),'0.14.0')
