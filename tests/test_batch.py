"""Порядок записей и повторы в списке."""

import unittest

from a2t_lib.batch import ordered_files


class OrderedFilesTests(unittest.TestCase):
    def test_natural_order_without_duplicates(self):
        files = ordered_files(
            ["d/запись 10.m4a", "d/запись 2.m4a", "d/Запись 1.m4a", "d/запись 2.m4a"]
        )
        self.assertEqual(
            [path.name for path in files], ["Запись 1.m4a", "запись 2.m4a", "запись 10.m4a"]
        )


if __name__ == "__main__":
    unittest.main()
