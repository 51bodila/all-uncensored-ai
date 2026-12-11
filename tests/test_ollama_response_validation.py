import http.client
import io
import unittest
from unittest import mock
from uai import ollama


class OllamaResponseTests(unittest.TestCase):
    def request(self, body):
        opener = mock.Mock()
        opener.open.return_value = io.BytesIO(body)
        with mock.patch.object(ollama, "_opener", return_value=opener):
            return ollama._request("/api/version")

    def test_invalid_json_and_non_object_replies_raise_protocol_errors(self):
        for body in (b'<html>unavailable</html>', b'[]', b'null', b'"unavailable"',
                     b'{"done": false}\nnot json\n'):
            with self.subTest(body=body):
                with self.assertRaises(ollama.OllamaError):
                    self.request(body)

    def test_empty_delete_reply_and_valid_streamed_objects_are_preserved(self):
        self.assertEqual(self.request(b''), {})
        self.assertEqual(self.request(b'{"done": false}\n{"done": true, "eval_count": 3}\n'),
                         {"done": True, "eval_count": 3})

    def test_truncated_http_response_is_wrapped_for_callers(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.side_effect = http.client.IncompleteRead(b'partial', 100)
        opener = mock.Mock()
        opener.open.return_value = response
        with mock.patch.object(ollama, "_opener", return_value=opener):
            with self.assertRaises(ollama.OllamaError):
                ollama._request("/api/version")

    def test_health_check_requires_an_ollama_version(self):
        with mock.patch.object(ollama, "_request", return_value={}):
            self.assertFalse(ollama.server_up())


if __name__ == "__main__":
    unittest.main()
