import unittest
from uai import models,phone

class FileMetadataTests(unittest.TestCase):
    def test_repository_subdirectory_is_retained(self):
        m=models.normalize([{'name':'Nested','repo':'o/nested','files':[{'quant':'Q4_K_M','size_gb':2,'rfilename':'quantized/weights.Q4_K_M.gguf'}]}])[0]
        self.assertEqual(phone.known_file(m,'Q4_K_M',online=False),'quantized/weights.Q4_K_M.gguf')
    def test_filename_survives_top_level_size_fallback(self):
        m=models.normalize([{'name':'Listed','repo':'o/listed','files':['weights.Q8_0.gguf'],'size_gb':2}])[0]
        self.assertEqual(m.files,{'Q8_0':'weights.Q8_0.gguf'})
        self.assertEqual(m.quants,{'Q8_0':2})
