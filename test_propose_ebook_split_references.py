import unittest
from collections import Counter

from propose_ebook_split_references import codes_for, small_partition


class EbookSplitTests(unittest.TestCase):
    def test_book_preserving_gutenberg_partition_is_optimal(self):
        sizes = {"a": 6560, "b": 3592, "c": 3444, "d": 3164, "e": 2256, "f": 1885}
        assigned = small_partition(sizes)
        counts = Counter()
        for group, size in sizes.items():
            counts[assigned[group]] += size
        self.assertEqual(counts[0], 16760)
        self.assertEqual(sorted([counts[1], counts[2]]), [1885, 2256])

    def test_held_rows_remain_held_and_other_book_rows_stay_together(self):
        datasets = {"passages": [("book-a", False), ("book-a", True), ("book-a", False)],
                    "review": [("book-b", True)]}
        result = codes_for(datasets, {"book-a": 1})
        self.assertEqual(list(result["passages"]), [1, 3, 1])
        self.assertEqual(list(result["review"]), [3])

    def test_small_partition_requires_three_groups(self):
        with self.assertRaises(ValueError):
            small_partition({"a": 90, "b": 10})


if __name__ == "__main__":
    unittest.main()
