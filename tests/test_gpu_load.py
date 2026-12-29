"""Занятость видеокарты: когда ждать, а когда можно запускать модели."""

import subprocess
import unittest
from unittest import mock

from a2t_lib import hardware
from a2t_lib.hardware import GpuLoad
from a2t_lib.models import PROFILES, find_model

GAME = GpuLoad(utilization=93, memory_free_mb=700, memory_total_mb=16376)
MENU = GpuLoad(utilization=12, memory_free_mb=700, memory_total_mb=16376)
IDLE = GpuLoad(utilization=4, memory_free_mb=14900, memory_total_mb=16376)


class BusyTests(unittest.TestCase):
    def test_game_is_busy_even_with_free_memory(self):
        self.assertIn("93%", hardware.gpu_busy_reason(3000, GAME))
        self.assertIn("видеопамяти", hardware.gpu_busy_reason(3000, MENU))
        self.assertEqual(hardware.gpu_busy_reason(3000, IDLE), "")

    def test_small_card_does_not_wait_forever(self):
        small = GpuLoad(utilization=1, memory_free_mb=3500, memory_total_mb=4096)
        self.assertEqual(hardware.gpu_busy_reason(9000, small), "")

    def test_default_set_fits_into_eight_gigabytes(self):
        need = hardware.memory_needed_mb(find_model(name).size_mb for name in PROFILES[0].models)
        # Рабочий стол и браузер занимают до 2,5 ГБ.
        self.assertEqual(hardware.gpu_busy_reason(need, GpuLoad(3, 5_700, 8_192)), "")

    def test_no_nvidia_means_nothing_to_wait_for(self):
        with mock.patch.object(hardware, "gpu_load", return_value=None):
            self.assertEqual(hardware.gpu_busy_reason(3000), "")

    def test_load_is_parsed_and_errors_are_tolerated(self):
        for stdout, expected in (
            ("93, 1036, 16376, 2790, 3105\n", 84),  # игра
            ("49, 1036, 16376, 240, 3105\n", 4),  # рабочий стол на частоте покоя
            ("93, 1036, 16376, [N/A], [N/A]\n", 93),
        ):
            done = subprocess.CompletedProcess([], 0, stdout=stdout)
            with mock.patch.object(hardware.subprocess, "run", return_value=done):
                self.assertEqual(hardware.gpu_load(), GpuLoad(expected, 1036, 16376))
        with mock.patch.object(hardware.subprocess, "run", side_effect=OSError):
            self.assertIsNone(hardware.gpu_load())
        broken = subprocess.CompletedProcess([], 0, stdout="[N/A], 1, 2\n")
        with mock.patch.object(hardware.subprocess, "run", return_value=broken):
            self.assertIsNone(hardware.gpu_load())


class WaitTests(unittest.TestCase):
    def _wait(self, *loads, **kwargs):
        pauses = []
        with mock.patch.object(hardware, "gpu_load", side_effect=list(loads)) as probe:
            hardware.wait_for_gpu(3000, pause=pauses.append, **kwargs)
        return probe.call_count, len(pauses)

    def test_free_card_starts_at_once(self):
        self.assertEqual(self._wait(IDLE), (1, 0))

    def test_after_a_game_three_quiet_checks_are_needed(self):
        log = []
        loads = [GAME] * hardware.QUICK_CHECKS + [GAME, IDLE, GAME, IDLE, IDLE, IDLE]
        checks, _ = self._wait(*loads, log=log.append)
        self.assertEqual(checks, len(loads))
        self.assertEqual(len(log), 1)

    def test_tail_of_own_previous_job_is_not_a_game(self):
        log = []
        self.assertEqual(self._wait(GAME, IDLE, log=log.append), (2, 1))
        self.assertEqual(log, [])

    def test_cancel_stops_waiting(self):
        answers = iter([False, False, True])
        with self.assertRaises(InterruptedError):
            self._wait(*[GAME] * 6, cancel_check=lambda: next(answers))


if __name__ == "__main__":
    unittest.main()
