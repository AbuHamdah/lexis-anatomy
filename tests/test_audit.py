import hashlib
import unittest

import numpy as np

from lexis_anatomy import audit_packed, audit_square, audit_with_reference, make_manifest


class AnatomicalAuditTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.array([[1, .1, -.2, .3], [.1, 1, .5, .2], [-.2, .5, 1, -.3], [.3, .2, -.3, 1]])
        self.atlas_ids = [11, 23, 37, 49]
        self.permutation = np.array([2, 0, 3, 1])
        self.reordered = self.reference[np.ix_(self.permutation, self.permutation)]
        self.manifest = make_manifest(self.reference, self.atlas_ids, {
            "snapshot": "test-v1", "atlas": "synthetic", "sha256": {"source": hashlib.sha256(b"fixture").hexdigest()},
        })

    def test_joint_change_without_reference_is_unresolved(self):
        result = audit_square(self.reordered)
        self.assertEqual(result.status, "unresolved")
        self.assertFalse(result.flagged)
        self.assertIsNone(result.mapping)

    def test_bound_reference_recovers_both_axes(self):
        result, binding = audit_with_reference(self.reordered, self.reference, None, self.atlas_ids,
                                               manifest=self.manifest, require_manifest=True)
        self.assertEqual((result.status, binding), ("corrected", "bound"))
        np.testing.assert_array_equal(result.mapping, np.tile(self.permutation, (2, 1)))

    def test_clean_export_has_no_alert(self):
        result, binding = audit_with_reference(self.reference, self.reference, None, self.atlas_ids,
                                               manifest=self.manifest, require_manifest=True)
        self.assertEqual((result.status, binding), ("verified", "bound"))
        self.assertFalse(result.flagged)

    def test_strict_binding_rejects_stale_matrix(self):
        result, binding = audit_with_reference(self.reordered, self.reordered, None, self.atlas_ids,
                                               manifest=self.manifest, require_manifest=True)
        self.assertEqual((result.status, binding), ("unresolved", "rejected"))
        self.assertEqual(result.reason, "reference_values_disagree_with_manifest")

    def test_packed_tie_abstains(self):
        matrix = self.reference.copy()
        matrix[1, 0] = matrix[0, 1] = matrix[2, 0]
        result = audit_packed(np.array([matrix[1, 0]]), [[0, 1]], 4, matrix)
        self.assertEqual(result.reason, "multiple_admissible_labels")
        self.assertIsNone(result.mapping)


if __name__ == "__main__":
    unittest.main()
