"""Bind a labeled Pearson reference to an independently obtained source record."""

import hashlib
import re

import numpy as np


SCHEMA = "lexis-reference-binding-v1"
SHA256 = re.compile(r"[0-9a-f]{64}")


def reference_digest(values):
    numbers = np.array(values, dtype="<f8", order="C", copy=True)
    if numbers.ndim != 2 or not np.isfinite(numbers).all():
        raise ValueError("A reference manifest requires a finite two-dimensional array.")
    numbers[numbers == 0] = 0
    shape = np.asarray(numbers.shape, dtype="<u8")
    return hashlib.sha256(shape.tobytes() + numbers.tobytes(order="C")).hexdigest()


def make_manifest(reference, roi_ids, source, *, max_atol=0.0):
    identifiers = [str(roi) for roi in roi_ids]
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("A reference manifest requires distinct ordered ROI IDs.")
    if np.shape(reference) != (len(identifiers), len(identifiers)):
        raise ValueError("The ROI list must describe both reference axes.")
    if not isinstance(source, dict) or not source.get("snapshot") or not source.get("atlas"):
        raise ValueError("Identify the acquisition snapshot and atlas in the source record.")
    hashes = source.get("sha256", {})
    if (not isinstance(hashes, dict) or not hashes
            or not all(isinstance(digest, str) and SHA256.fullmatch(digest) for digest in hashes.values())):
        raise ValueError("Supply source SHA-256 digests from the verified acquisition record.")
    if not np.isfinite(max_atol) or max_atol < 0:
        raise ValueError("The reference tolerance limit must be finite and nonnegative.")
    return {"schema": SCHEMA, "scale": "pearson_r", "ordered_roi_ids": identifiers,
            "matrix_sha256": reference_digest(reference), "max_atol": float(max_atol), "source": source}


def check_manifest(reference, roi_ids, manifest, atol):
    if reference is None:
        return "no_labeled_reference"
    if not isinstance(manifest, dict):
        return "invalid_reference_manifest"
    if manifest.get("schema") != SCHEMA or manifest.get("scale") != "pearson_r":
        return "unrecognized_reference_manifest"
    try:
        expected = make_manifest(reference, roi_ids, manifest["source"], max_atol=manifest["max_atol"])
    except (KeyError, TypeError, ValueError):
        return "invalid_reference_manifest"
    if manifest.get("ordered_roi_ids") != expected["ordered_roi_ids"]:
        return "reference_roi_order_disagrees"
    if manifest.get("matrix_sha256") != expected["matrix_sha256"]:
        return "reference_values_disagree_with_manifest"
    if atol > expected["max_atol"]:
        return "reference_tolerance_exceeds_manifest"
    return None
