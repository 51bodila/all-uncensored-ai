import unittest
from unittest import mock
from uai import detect

class CgroupRamTests(unittest.TestCase):
    def detect_ram(self,files):
        files=dict({'/proc/meminfo':'MemTotal: 16777216 kB'},**files)
        with mock.patch.object(detect,'_read',side_effect=lambda p:files.get(str(p))): return detect._ram_bytes('linux')
    def test_v2_process_and_parent_limits_are_both_respected(self):
        actual=self.detect_ram({'/proc/self/cgroup':'0::/tenant/work','/sys/fs/cgroup/memory.max':'max','/sys/fs/cgroup/tenant/memory.max':str(8*detect.GIB),'/sys/fs/cgroup/tenant/work/memory.max':str(12*detect.GIB)})
        self.assertEqual(actual,8*detect.GIB)
    def test_namespaced_v2_root_limit(self):
        self.assertEqual(self.detect_ram({'/sys/fs/cgroup/memory.max':str(4*detect.GIB)}),4*detect.GIB)
    def test_v1_memory_controller_limit(self):
        actual=self.detect_ram({'/proc/self/cgroup':'5:cpu,memory:/job','/sys/fs/cgroup/memory/job/memory.limit_in_bytes':str(6*detect.GIB)})
        self.assertEqual(actual,6*detect.GIB)
    def test_unlimited_invalid_and_larger_limits_keep_physical_ram(self):
        for value in ('max','broken',str(1<<63),str(32*detect.GIB)):
            with self.subTest(value=value): self.assertEqual(self.detect_ram({'/sys/fs/cgroup/memory.max':value}),16*detect.GIB)
