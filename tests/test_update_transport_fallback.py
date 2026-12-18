import http.client
import json
import unittest
from uai import update


class UpdateTransportFallbackTests(unittest.TestCase):
    def test_incomplete_primary_response_uses_valid_fallback(self):
        data = json.dumps([{"name": "Example", "hf_repo": "org/model", "quants": {"Q4_K_M": 2}}]).encode()
        seen = []

        def download(url):
            seen.append(url)
            if url == update.PRIMARY_URL:
                raise http.client.IncompleteRead(b"partial", 20)
            return data

        downloaded, items, source = update.fetch(downloader=download)
        self.assertEqual(source, update.FALLBACK_URL)
        self.assertEqual(downloaded, data)
        self.assertEqual(len(items), 1)
        self.assertEqual(seen, [update.PRIMARY_URL, update.FALLBACK_URL])

    def test_all_transport_failures_are_reported_as_an_update_error(self):
        def download(url):
            raise http.client.IncompleteRead(b"partial", 20)

        with self.assertRaises(update.UpdateError) as error:
            update.fetch(downloader=download)
        self.assertIn(update.PRIMARY_URL, str(error.exception))
        self.assertIn(update.FALLBACK_URL, str(error.exception))


if __name__ == "__main__":
    unittest.main()
