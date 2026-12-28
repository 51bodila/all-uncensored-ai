import tempfile
import unittest
from pathlib import Path
from uai import detect

class AmdMemoryTests(unittest.TestCase):
    def probe(self,used):
        with tempfile.TemporaryDirectory() as td:
            dev=Path(td)/'card0'/'device';dev.mkdir(parents=True)
            (dev/'vendor').write_text('0x1002')
            (dev/'mem_info_vram_total').write_text(str(8*detect.GIB))
            if used is not None: (dev/'mem_info_vram_used').write_text(used)
            return detect._amd_linux(td)
    def test_other_applications_used_vram_reduces_the_budget(self):
        gpus=self.probe(str(7*detect.GIB))
        self.assertEqual(gpus[0].get('vram_used_gb'),7)
        hw=detect.finish({'os':'linux','ram_gb':16,'gpus':gpus})
        self.assertEqual(hw['budget_gb'],1)
    def test_absent_or_invalid_usage_keeps_the_existing_floor(self):
        for value in (None,'unavailable','-1'):
            with self.subTest(value=value):
                hw=detect.finish({'os':'linux','ram_gb':16,'gpus':self.probe(value)})
                self.assertEqual(hw['budget_gb'],7.5)
