"""Тесты GPU-диагностики и VRAM-рекомендаций."""

import unittest

from a2t_lib.hardware import GpuInfo


class TestHardware(unittest.TestCase):
    def test_gpu_summary(self):
        gpu = GpuInfo(0, "RTX Test", memory_total_mb=8192, runtime_ready=True)
        self.assertIn("RTX Test", gpu.summary())
        self.assertIn("8 ГБ", gpu.summary())
        self.assertIn("CUDA готова", gpu.summary())


if __name__ == "__main__":
    unittest.main()
