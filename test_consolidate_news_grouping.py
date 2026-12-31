import unittest

from consolidate_news_grouping import combine


class NewsGroupingTests(unittest.TestCase):
    def test_overlapping_field_groups_are_merged(self):
        groups = [{"records": [{"data_row": 1}, {"data_row": 2}]},
                  {"records": [{"data_row": 2}, {"data_row": 3}]}]
        self.assertEqual(combine(groups), [[1, 2, 3]])
        with self.assertRaises(ValueError):
            combine([{"records": [{"data_row": 1}, {"data_row": 1}]}])


if __name__ == "__main__":
    unittest.main()
