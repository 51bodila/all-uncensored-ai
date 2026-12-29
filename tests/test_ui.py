import ctypes
import sys
import types
import unittest
from unittest import mock

from uai import ui

VT = 0x0004


class WindowsVTTests(unittest.TestCase):
    def test_sets_vt_on_stdout_and_stderr(self):
        modes = {}

        def get_console_mode(handle, ref):
            ref._obj.value = 0
            return 1

        def set_console_mode(handle, mode):
            modes[handle] = mode
            return 1

        kernel32 = types.SimpleNamespace(
            GetStdHandle=lambda std: {"-11": 11, "-12": 12}[str(std)],
            GetConsoleMode=get_console_mode,
            SetConsoleMode=set_console_mode,
        )
        fake = types.SimpleNamespace(
            windll=types.SimpleNamespace(kernel32=kernel32),
            c_uint32=ctypes.c_uint32,
            byref=ctypes.byref,
            c_void_p=ctypes.c_void_p,
        )
        with mock.patch.object(ui.os, "name", "nt"), \
                mock.patch.dict(sys.modules, {"ctypes": fake}), \
                mock.patch.object(ui, "_WIN_VT_DONE", False):
            ui._enable_windows_vt()
        self.assertEqual(modes[11] & VT, VT)
        self.assertEqual(modes[12] & VT, VT)

    def test_does_nothing_off_windows(self):
        with mock.patch.object(ui.os, "name", "posix"), mock.patch.object(ui, "_WIN_VT_DONE", False):
            ui._enable_windows_vt()
        self.assertFalse(ui._WIN_VT_DONE)


if __name__ == "__main__":
    unittest.main()
