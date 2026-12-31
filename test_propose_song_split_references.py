import unittest

from propose_song_split_references import calculate


def ref(collection, line, source_id):
    return {"collection": collection, "extracted_line": line, "source_id": source_id}


class SongSplitTests(unittest.TestCase):
    def test_cross_collection_hold_propagates(self):
        a = ("annamayya", 1, "1")
        b = ("wikisource", 2, "2")
        c = ("annamayya", 3, "3")
        assignments, held_groups = calculate(
            {"annamayya": [a, c], "wikisource": [b]},
            [[ref(*a), ref(*b)]], {b})
        self.assertEqual(assignments["annamayya"][0], 3)
        self.assertEqual(assignments["wikisource"][0], 3)
        self.assertNotEqual(assignments["annamayya"][1], 3)
        self.assertEqual(held_groups, 1)

    def test_grouped_unheld_songs_share_split(self):
        a = ("annamayya", 1, "1")
        b = ("wikisource", 2, "2")
        assignments, held_groups = calculate(
            {"annamayya": [a], "wikisource": [b]}, [[ref(*a), ref(*b)]], set())
        self.assertEqual(assignments["annamayya"][0], assignments["wikisource"][0])
        self.assertEqual(held_groups, 0)

    def test_overlapping_groups_rejected(self):
        a = ref("annamayya", 1, "1")
        b = ref("wikisource", 2, "2")
        c = ref("annamayya", 3, "3")
        with self.assertRaises(ValueError):
            calculate({}, [[a, b], [a, c]], set())


if __name__ == "__main__":
    unittest.main()
