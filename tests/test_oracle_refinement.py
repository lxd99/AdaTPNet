"""Exhaustive reference for the Section IV oracle, including tied scores."""

from itertools import product
import unittest

import numpy as np

from scripts.oracle_refinement import minimum_refinements


class OracleTest(unittest.TestCase):
    def test_all_small_queries(self):
        for n in range(1, 5):
            pairs = np.array(list(product((-1, 0, 1), repeat=2 * n)))
            memory, embedding = pairs[:, :n], pairs[:, n:]
            cost, rank, memory_rank, target = minimum_refinements(memory, embedding)
            expected_target = (embedding >= embedding[:, :1]).sum(axis=1)
            np.testing.assert_array_equal(target, expected_target)
            np.testing.assert_array_equal(memory_rank, (memory >= memory[:, :1]).sum(axis=1))
            masks = sorted(product((False, True), repeat=n), key=lambda m: (sum(m), m[0]))
            best = np.full(len(pairs), n + 1)
            best_rank = np.zeros(len(pairs), dtype=int)
            for mask in masks:
                scores = np.where(mask, embedding, memory)
                candidate_rank = 1 + (scores[:, 1:] >= scores[:, :1]).sum(axis=1)
                improve = (candidate_rank <= target) & (sum(mask) < best)
                best[improve] = sum(mask)
                best_rank[improve] = candidate_rank[improve]
            np.testing.assert_array_equal(cost, best)
            np.testing.assert_array_equal(rank, best_rank)
            np.testing.assert_array_equal(cost == 0, memory_rank <= target)
