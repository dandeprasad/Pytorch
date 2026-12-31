import random
import unittest

from audit_song_near_duplicates import connected_groups, qualifying_pairs, shingles


class SongNearDuplicateTests(unittest.TestCase):
    def test_prefix_join_matches_brute_force(self):
        rng = random.Random(31)
        sets = [set(rng.sample(range(30), rng.randrange(3, 25))) for _ in range(120)]
        sets.extend([sets[0].copy(), sets[1] | {99}, set()])
        actual = {(a, b) for a, b, _, _ in qualifying_pairs(sets)}
        expected = {
            (a, b) for b in range(len(sets)) for a in range(b)
            if sets[a] and sets[b] and 5 * len(sets[a] & sets[b]) >= 4 * len(sets[a] | sets[b])
        }
        self.assertEqual(actual, expected)

    def test_similarity_boundary_and_transitive_groups(self):
        pairs = qualifying_pairs([{1, 2, 3, 4}, {1, 2, 3, 4, 5}, {1, 2, 3, 5}])
        self.assertEqual({(a, b) for a, b, _, _ in pairs}, {(0, 1), (1, 2)})
        self.assertEqual(connected_groups(pairs), [[0, 1, 2]])

    def test_short_text_is_not_compared(self):
        self.assertEqual(shingles("short"), set())
        self.assertEqual(shingles("A " * 25), shingles("a " * 25))


if __name__ == "__main__":
    unittest.main()
