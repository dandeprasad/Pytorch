import unittest

from consolidate_song_grouping import combine


class ConsolidatedSongGroupingTests(unittest.TestCase):
    def test_transitive_evidence_and_unrecognized_reference(self):
        refs = [{"collection": "a", "extracted_line": i, "source_id": str(i)} for i in range(1, 4)]
        valid = {("a", i, str(i)) for i in range(1, 4)}
        exact = {"possible_exact_duplicate_groups": [{"records": refs[:2]}]}
        title = {"matching_title_groups": [{"records": refs[1:]}]}
        near = {"pairs": []}
        result = combine(exact, title, near, valid)
        self.assertEqual(len(result["groups"]), 1)
        self.assertEqual(result["records_in_groups"], 3)
        self.assertEqual(result["relationship_edge_counts"], {"exact_normalized_text": 1,
                                                             "same_normalized_title": 1})
        with self.assertRaises(ValueError):
            combine(exact, title, near, {("a", 1, "1")})


if __name__ == "__main__":
    unittest.main()
