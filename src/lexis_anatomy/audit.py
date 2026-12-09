"""Check an anatomical lookup against a labeled, same-source connectome."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from .reference import check_manifest


@dataclass(frozen=True)
class Verdict:
    status: str
    flagged: bool
    reason: str
    mapping: np.ndarray | None = None


def triangle_pairs(n, *, upper=False):
    indices = np.triu_indices(n, k=1) if upper else np.tril_indices(n, k=-1)
    return np.sort(np.column_stack(indices), axis=1)


def identity_square(n):
    return np.tile(np.arange(n), (2, 1))


def structural_flags(values, atol=1e-8):
    asymmetry = not np.allclose(values, values.T, rtol=0, atol=atol)
    diagonal = not np.allclose(np.diag(values), 1.0, rtol=0, atol=atol)
    return asymmetry, diagonal


def encoded(values, decimals):
    if not 0 <= decimals <= 12:
        raise ValueError("Set the comparison precision from 0 to 12 decimal places.")
    if np.max(np.abs(values), initial=0) > 1 + 1e-8:
        raise ValueError("Inputs must contain correlations in [-1, 1].")
    return np.rint(values * 10**decimals).astype(np.int64)


def match(observed, reference, *, force_unique):
    """Use exact signatures without choosing among indistinguishable candidates."""
    groups = defaultdict(list)
    for j, signature in enumerate(reference):
        groups[signature].append(j)
    counts = defaultdict(int)
    assignment = []
    ambiguous = False
    for signature in observed:
        options = groups.get(signature, ())
        used = counts[signature]
        if used >= len(options):
            return None, "no_reference_match"
        ambiguous |= len(options) > 1
        assignment.append(options[used])
        counts[signature] += 1
    if ambiguous and not force_unique:
        return None, "multiple_admissible_labels"
    return np.asarray(assignment, dtype=int), "matched"


def check_tolerance(atol):
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Absolute tolerance must be finite and nonnegative.")


def bounded_candidates(observed, reference, atol):
    """Yield the complete set of full-profile candidates for each position."""
    profiles, trials = np.asarray(reference), np.asarray(observed)
    if profiles.ndim == 1:
        profiles, trials = profiles[:, None], trials[:, None]
    by_first = np.argsort(profiles[:, 0], kind="stable")
    ordered_first = profiles[by_first, 0]
    lower = np.searchsorted(ordered_first, np.nextafter(trials[:, 0] - atol, -np.inf), side="left")
    upper = np.searchsorted(ordered_first, np.nextafter(trials[:, 0] + atol, np.inf), side="right")
    for trial, lo, hi in zip(trials, lower, upper, strict=True):
        candidates = by_first[lo:hi]
        yield candidates[np.all(np.abs(profiles[candidates] - trial) <= atol, axis=1)]


def bounded_match(observed, reference, atol):
    """Require one distinct full-profile candidate per position at the stated bound."""
    assignment = []
    for possible in bounded_candidates(observed, reference, atol):
        if len(possible) != 1:
            return None, "multiple_admissible_labels" if len(possible) else "no_reference_match"
        assignment.append(possible[0])
    if len(set(assignment)) != len(assignment):
        return None, "non_bijective_assignment"
    return np.asarray(assignment, dtype=int), "matched"


def read_reference(reference, decimals, atol=0.0):
    reference = np.asarray(reference, dtype=float)
    if (reference.ndim != 2 or reference.shape[0] == 0 or reference.shape[0] != reference.shape[1]
            or not np.isfinite(reference).all() or any(structural_flags(reference))):
        raise ValueError("The labeled reference must be a finite symmetric correlation matrix with unit diagonal.")
    if atol:
        if np.max(np.abs(reference), initial=0) > 1 + 1e-8:
            raise ValueError("Inputs must contain correlations in [-1, 1].")
        return reference
    return encoded(reference, decimals)


def validate_pairs(declared, count, atlas_size):
    declared = np.asarray(declared)
    if (declared.shape != (count, 2) or not np.issubdtype(declared.dtype, np.integer)
            or (declared < 0).any() or (declared >= atlas_size).any()):
        raise ValueError("The declared lookup must give two valid zero-based ROI indices per column.")
    return np.sort(declared, axis=1)


def audit_square(values, reference=None, declared=None, *, decimals=10, force_unique=False, atol=0.0):
    check_tolerance(atol)
    if atol and force_unique:
        raise ValueError("Forced tie-breaking is available only for the exact benchmark comparator.")
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("A square export must contain a nonempty square matrix.")
    n = len(values)
    if declared is None:
        declared = identity_square(n)
    declared = np.asarray(declared)
    if not np.array_equal(np.sort(declared, axis=-1), identity_square(n)):
        raise ValueError("Each declared axis must be a permutation of the reference ROI indices.")
    if not np.isfinite(values).all():
        return Verdict("unresolved", False, "incomplete_export")
    structural = any(structural_flags(values, max(1e-8, atol)))
    if reference is None:
        return Verdict("unresolved", structural, "no_labeled_reference")
    target = read_reference(reference, decimals, atol)
    if target.shape != values.shape:
        raise ValueError("The reference and export must use the same ROI set.")
    observed = values if atol else encoded(values, decimals)
    axes = []
    for trial, known in ((observed, target), (observed.T, target.T)):
        trial_profiles, known_profiles = np.sort(trial, axis=1), np.sort(known, axis=1)
        if atol:
            match_for_axis, reason = bounded_match(trial_profiles, known_profiles, atol)
        else:
            match_for_axis, reason = match([row.tobytes() for row in trial_profiles],
                                           [row.tobytes() for row in known_profiles], force_unique=force_unique)
        if match_for_axis is None:
            return Verdict("unresolved", structural, reason)
        axes.append(match_for_axis)
    reassembled = target[np.ix_(*axes)]
    agrees = np.all(np.abs(observed - reassembled) <= atol) if atol else np.array_equal(observed, reassembled)
    if not agrees:
        return Verdict("unresolved", structural, "full_matrix_disagrees")
    mapping = np.stack(axes)
    changed = not np.array_equal(mapping, declared)
    return Verdict("corrected" if changed else "verified", structural or changed, "matched_entire_export", mapping)


def audit_packed(values, declared, atlas_size, reference=None, *, decimals=10, force_unique=False, atol=0.0):
    check_tolerance(atol)
    if atol and force_unique:
        raise ValueError("Forced tie-breaking is available only for the exact benchmark comparator.")
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("A packed export must contain a nonempty feature vector.")
    declared = validate_pairs(declared, len(values), atlas_size)
    if not np.isfinite(values).all():
        return Verdict("unresolved", False, "incomplete_export")
    if reference is None:
        return Verdict("unresolved", False, "no_labeled_reference")
    target = read_reference(reference, decimals, atol)
    if len(target) != atlas_size:
        raise ValueError("The reference and lookup must use the same ROI set.")
    pairs = triangle_pairs(atlas_size)
    pair_values = target[tuple(pairs.T)]
    if atol:
        indices, reason = bounded_match(values, pair_values, atol)
    else:
        observed = encoded(values, decimals)
        indices, reason = match(observed.tolist(), pair_values.tolist(), force_unique=force_unique)
    if indices is None:
        return Verdict("unresolved", False, reason)
    mapping = pairs[indices]
    changed = not np.array_equal(mapping, declared)
    return Verdict("corrected" if changed else "verified", changed, "matched_every_column", mapping)


def audit_with_reference(values, reference, declared, roi_ids, *, form="square", manifest=None,
                         require_manifest=False, decimals=10, atol=0.0):
    """Allow a certified assignment only after a supplied source binding succeeds."""
    check_tolerance(atol)
    if form not in {"square", "packed"}:
        raise ValueError("Unknown export form.")
    values = np.asarray(values, dtype=float)
    if form == "square" and values.shape != (len(roi_ids), len(roi_ids)):
        raise ValueError("The ROI table must describe the full square export region set.")
    if manifest is not None or require_manifest:
        reason = "missing_reference_manifest" if manifest is None else check_manifest(reference, roi_ids, manifest, atol)
        if reason:
            structural = form == "square" and np.isfinite(values).all() and any(structural_flags(values, max(1e-8, atol)))
            return Verdict("unresolved", bool(structural), reason), "rejected"
    if form == "square":
        result = audit_square(values, reference, declared, decimals=decimals, atol=atol)
    else:
        result = audit_packed(values, declared, len(roi_ids), reference, decimals=decimals, atol=atol)
    return result, "bound" if manifest is not None else "unbound"


def output_dict(verdict):
    result = asdict(verdict)
    if verdict.mapping is not None:
        result["mapping"] = verdict.mapping.tolist()
    return result


def read_roi_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    try:
        ordered = [int(row["roi_index"]) for row in rows] == list(range(len(rows)))
        unique = len({row["atlas_id"] for row in rows}) == len(rows)
    except (KeyError, ValueError) as exc:
        raise ValueError("The ROI table must give ordered zero-based indices and unique atlas IDs.") from exc
    if not rows or not ordered or not unique:
        raise ValueError("The ROI table must give ordered zero-based indices and unique atlas IDs.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("square", "packed"))
    parser.add_argument("--values", required=True, type=Path, help="NumPy .npy export.")
    parser.add_argument("--roi-table", required=True, type=Path, help="Ordered reference ROI TSV.")
    parser.add_argument("--reference", type=Path, help="Labeled same-source reference matrix in ROI-table order.")
    parser.add_argument("--declared", type=Path, help="Zero-based .npy lookup. Required for packed inputs.")
    parser.add_argument("--decimals", type=int, default=10)
    parser.add_argument("--atol", type=float, default=0.0, help="Prespecified Pearson bound for separately serialized coefficients.")
    parser.add_argument("--reference-manifest", type=Path, help="Independently obtained reference-to-ROI binding record.")
    parser.add_argument("--manifest-sha256", help="Optional expected digest of the trusted binding record.")
    parser.add_argument("--require-reference-proof", action="store_true", help="Return unresolved if a valid binding is unavailable.")
    parser.add_argument("--require-verified", action="store_true", help="Exit 3 unless the declared mapping is verified with a valid binding and no alerts.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    roi_table = read_roi_table(args.roi_table)
    ids = np.asarray([row["atlas_id"] for row in roi_table])
    values = np.load(args.values, allow_pickle=False)
    ref = None if args.reference is None else np.load(args.reference, allow_pickle=False)
    declared = None if args.declared is None else np.load(args.declared, allow_pickle=False)
    if ref is not None and ref.shape != (len(ids), len(ids)):
        parser.error("The ROI table must describe the reference matrix axes.")
    if args.format == "square":
        if values.shape != (len(ids), len(ids)):
            parser.error("The ROI table must describe the full set of export regions.")
    else:
        if declared is None:
            parser.error("Packed inputs require --declared.")
    manifest = None
    if args.manifest_sha256 is not None and args.reference_manifest is None:
        parser.error("A manifest checksum requires --reference-manifest.")
    if args.reference_manifest is not None:
        data = args.reference_manifest.read_bytes()
        if args.manifest_sha256 is not None and hashlib.sha256(data).hexdigest() != args.manifest_sha256.lower():
            parser.error("The supplied manifest differs from the expected independent checksum.")
        manifest = json.loads(data)
    verdict, binding = audit_with_reference(values, ref, declared, ids, form=args.format, manifest=manifest,
                                             require_manifest=args.require_reference_proof or args.require_verified,
                                             decimals=args.decimals, atol=args.atol)
    result = output_dict(verdict)
    result["reference_binding"] = binding
    if verdict.mapping is not None:
        result["atlas_ids"] = ids[verdict.mapping].tolist()
    serialized = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")
    return 3 if args.require_verified and (verdict.status != "verified" or verdict.flagged) else 0


if __name__ == "__main__":
    raise SystemExit(main())
