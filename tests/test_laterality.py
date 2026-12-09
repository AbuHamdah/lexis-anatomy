from itertools import permutations
import unittest

import numpy as np

from lexis_anatomy.laterality import audit_laterality, crossing_count, injective_extrema


class LateralityTests(unittest.TestCase):
    ids = (1, 2, 3, 4)
    sides = ("L", "L", "R", "R")

    def test_packed_matchings_share_the_reference_edges(self):
        reference = np.array([[1, .2, .2, .3], [.2, 1, .1, .4],
                              [.2, .1, 1, -.3], [.3, .4, -.3, 1]])
        both = audit_laterality([.2, .2], reference, self.ids, self.sides, form="packed")
        first = audit_laterality([.2, .2], reference, self.ids, self.sides, form="packed", selected=[0])
        self.assertEqual((both.minimum, both.maximum, both.status), (1, 1, "no_crossing_majority"))
        self.assertEqual((first.minimum, first.maximum, first.status), (0, 1, "unresolved"))
        self.assertEqual(len(np.unique(both.minimum_mapping, axis=0)), 2)

    def test_square_optima_equal_exhaustive_feasible_maps(self):
        reference = np.array([[1, .2, 1, .3], [.2, 1, .2, .4], [1, .2, 1, .3], [.3, .4, .3, 1]])
        order = [2, 1, 0, 3]
        observed = reference[np.ix_(order, order)]
        for selected in (np.array([[0, 1], [2, 1]]), np.array([[0, 1]]), np.array([[0, 2], [2, 1], [3, 1]])):
            counts = []
            for a in permutations(range(4)):
                for b in permutations(range(4)):
                    if np.array_equal(observed, reference[np.ix_(a, b)]):
                        ids = np.column_stack((np.asarray(a)[selected[:, 0]], np.asarray(b)[selected[:, 1]]))
                        counts.append(crossing_count(self.sides, ids))
            verdict = audit_laterality(observed, reference, self.ids, self.sides, form="square", selected=selected)
            self.assertEqual((verdict.minimum, verdict.maximum), (min(counts), max(counts)))

    def test_rounding_can_create_ambiguity(self):
        reference = np.array([[1, .201, .204, .3], [.201, 1, .1, .4],
                              [.204, .1, 1, -.3], [.3, .4, -.3, 1]])
        fine = audit_laterality([.204], reference, self.ids, self.sides, form="packed", decimals=3)
        coarse = audit_laterality([.204], reference, self.ids, self.sides, form="packed", decimals=2)
        bounded = audit_laterality([.2025], reference, self.ids, self.sides, form="packed", atol=.00151)
        self.assertEqual((fine.minimum, fine.maximum, fine.status), (1, 1, "crossing_majority"))
        self.assertEqual((coarse.minimum, coarse.maximum), (0, 1))
        self.assertEqual((bounded.minimum, bounded.maximum), (0, 1))

    def test_no_bounds_without_feasible_or_bound_reference(self):
        reference = np.array([[1, .2, .2, .3], [.2, 1, .1, .4],
                              [.2, .1, 1, -.3], [.3, .4, -.3, 1]])
        unavailable = audit_laterality([.4], reference, self.ids, self.sides, form="packed", require_manifest=True)
        infeasible = audit_laterality([.4, .4], reference, self.ids, self.sides, form="packed")
        self.assertEqual(unavailable.reason, "missing_reference_manifest")
        self.assertIsNone(unavailable.minimum)
        self.assertEqual(infeasible.reason, "no_feasible_mapping")
        self.assertIsNone(infeasible.maximum)

    def test_midline_never_counts_as_interhemispheric(self):
        self.assertEqual(crossing_count(["L", "R", "M"], [[0, 1], [0, 2], [2, 1]]), 1)

    def test_signed_differences_are_retained_in_sparse_assignment(self):
        candidates = [np.array([0, 1]), np.array([0, 1])]
        costs = [np.array([-3, 2]), np.array([1, -1])]
        low, high = injective_extrema(candidates, costs, 2)
        self.assertEqual((low[0], high[0]), (-4, 3))


if __name__ == "__main__":
    unittest.main()
