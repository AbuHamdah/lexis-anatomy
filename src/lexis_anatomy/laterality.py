"""Find sharp bounds on crossings among selected connectivity positions."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .audit import bounded_candidates, check_tolerance, encoded, read_reference, read_roi_table, triangle_pairs
from .reference import check_manifest


MAX_ASSIGNMENT_ARCS = 2_000_000
MAX_SQUARE_COMPARISONS = 2_000_000
SQUARE_TIME_LIMIT = 15.0


class UnresolvedBounds(Exception):
    """The declared constraints do not yield a certified feasible interval."""


@dataclass(frozen=True)
class Laterality:
    status: str
    reason: str
    selected_count: int
    majority_threshold: int
    minimum: int | None = None
    maximum: int | None = None
    minimum_mapping: np.ndarray | None = None
    maximum_mapping: np.ndarray | None = None
    ambiguous_domains: int | None = None
    reference_binding: str = "unbound"


def crossing_count(hemispheres, endpoint_pairs):
    sides = np.asarray(hemispheres)[np.asarray(endpoint_pairs)]
    return int(np.count_nonzero(((sides[:, 0] == "L") & (sides[:, 1] == "R"))
                               | ((sides[:, 0] == "R") & (sides[:, 1] == "L"))))


def bounded_decision(minimum, maximum, threshold):
    if minimum >= threshold:
        return "crossing_majority"
    if maximum < threshold:
        return "no_crossing_majority"
    return "unresolved"


def coefficient_candidates(observed, reference, atol):
    if atol:
        return list(bounded_candidates(observed, reference, atol))
    groups = defaultdict(list)
    for j, token in enumerate(reference):
        groups[token.tobytes()].append(j)
    indices = {key: np.asarray(group, dtype=int) for key, group in groups.items()}
    empty = np.empty(0, dtype=int)
    return [indices.get(token.tobytes(), empty) for token in observed]


def injective_extrema(domains, contributions, target_count):
    """Optimize integral, additive costs over injective assignments."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    sizes = [len(domain) for domain in domains]
    if not sizes or min(sizes) == 0 or len(sizes) > target_count:
        raise UnresolvedBounds("no_feasible_mapping")
    if sum(sizes) > MAX_ASSIGNMENT_ARCS:
        raise UnresolvedBounds("assignment_size_limit")
    locations = np.repeat(np.arange(len(sizes)), sizes)
    candidates = np.concatenate(domains)
    costs = np.concatenate(contributions)
    # Sparse matching requires nonzero weights, including for signed changes.
    offset = 1 - min(0, int(costs.min()))
    weights = costs + offset
    graph = csr_matrix((weights, (locations, candidates)), shape=(len(sizes), target_count))

    results = []
    for maximize in (False, True):
        try:
            rows, cols = min_weight_full_bipartite_matching(graph, maximize=maximize)
        except ValueError as exc:
            raise UnresolvedBounds("no_feasible_mapping") from exc
        if not np.array_equal(rows, np.arange(len(sizes))) or len(set(cols)) != len(rows):
            raise RuntimeError("The assignment solver did not return an injective witness.")
        values = np.asarray(graph[rows, cols]).ravel()
        if not (values > 0).all():
            raise RuntimeError("An assignment witness uses a forbidden candidate.")
        results.append((int(values.sum()) - offset * len(rows), cols))
    return tuple(results)


def packed_extrema(observed, reference, sides, selected, atol):
    pairs = triangle_pairs(len(sides))
    domains = coefficient_candidates(observed, reference[tuple(pairs.T)], atol)
    if min(map(len, domains)) == 0:
        raise UnresolvedBounds("no_feasible_mapping")
    if sum(map(len, domains)) > MAX_ASSIGNMENT_ARCS:
        raise UnresolvedBounds("assignment_size_limit")
    signed = sides[pairs]
    cross = ((signed[:, 0] == "L") & (signed[:, 1] == "R")) | ((signed[:, 0] == "R") & (signed[:, 1] == "L"))
    included = np.zeros(len(observed), dtype=bool)
    included[selected] = True
    contributions = [cross[domain].astype(int) * use for domain, use in zip(domains, included, strict=True)]
    low, high = injective_extrema(domains, contributions, len(pairs))
    mappings = [pairs[low[1]], pairs[high[1]]]
    counts = [crossing_count(sides, mapping[selected]) for mapping in mappings]
    if counts != [low[0], high[0]]:
        raise RuntimeError("An assignment witness does not attain the reported bound.")
    return counts, mappings, sum(len(domain) > 1 for domain in domains)


def _axis_witness(assignment, domains, variables):
    return np.array([domain[assignment[positions].argmax()]
                     for domain, positions in zip(domains, variables, strict=True)])


def _check_square_witness(observed, reference, mapping, atol):
    n = len(reference)
    return (np.array_equal(np.sort(mapping[0]), np.arange(n))
            and np.array_equal(np.sort(mapping[1]), np.arange(n))
            and (np.abs(observed - reference[np.ix_(*mapping)]) <= atol).all())


def _square_program(observed, reference, rows, cols, sides, selected, atol):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    n = len(reference)
    domains = rows + cols
    offsets = np.cumsum([0] + [len(domain) for domain in domains])
    variables = [np.arange(start, stop) for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    row_vars, col_vars = variables[:n], variables[n:]
    rr, cc, vv, lower, upper = [], [], [], [], []

    def constraint(index, weight, low, high):
        rr.extend([len(lower)] * len(index))
        cc.extend(index)
        vv.extend(weight)
        lower.append(low)
        upper.append(high)

    for candidates, indexes in ((rows, row_vars), (cols, col_vars)):
        incoming = [[] for _ in range(n)]
        for domain, options in zip(candidates, indexes, strict=True):
            constraint(options, [1] * len(options), 1, 1)
            for label, option in zip(domain, options, strict=True):
                incoming[label].append(option)
        for options in incoming:
            if not options:
                raise UnresolvedBounds("no_feasible_mapping")
            constraint(options, [1] * len(options), 1, 1)

    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            inconsistent = np.argwhere(np.abs(reference[np.ix_(row, col)] - observed[i, j]) > atol)
            for a, b in inconsistent:
                constraint([row_vars[i][a], col_vars[j][b]], [1, 1], 0, 1)

    crossing = []
    for i, j in selected:
        for left_side, right_side in (("L", "R"), ("R", "L")):
            a = row_vars[i][sides[rows[i]] == left_side].tolist()
            b = col_vars[j][sides[cols[j]] == right_side].tolist()
            if a and b:
                joint = int(offsets[-1] + len(crossing))
                crossing.append(joint)
                constraint([joint] + a, [1] + [-1] * len(a), -np.inf, 0)
                constraint([joint] + b, [1] + [-1] * len(b), -np.inf, 0)
                constraint([joint] + a + b, [1] + [-1] * (len(a) + len(b)), -1, np.inf)

    width = int(offsets[-1]) + len(crossing)
    matrix = csc_matrix((vv, (rr, cc)), shape=(len(lower), width), dtype=float)
    objective = np.zeros(width)
    objective[crossing] = 1
    counts, maps = [], []
    for sign in (1, -1):
        result = milp(sign * objective, integrality=np.ones(width), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={"mip_rel_gap": 0.0, "time_limit": SQUARE_TIME_LIMIT})
        if result.status == 2:
            raise UnresolvedBounds("no_feasible_mapping")
        if result.status != 0 or result.x is None:
            raise UnresolvedBounds("square_optimum_not_certified")
        rounded = np.rint(result.x).astype(int)
        mapping = np.stack((_axis_witness(rounded, rows, row_vars), _axis_witness(rounded, cols, col_vars)))
        if not _check_square_witness(observed, reference, mapping, atol):
            raise RuntimeError("The square solver returned a witness outside the declared evidence.")
        count = crossing_count(sides, np.column_stack((mapping[0, selected[:, 0]], mapping[1, selected[:, 1]])))
        if abs(count - sign * result.fun) > 1e-5:
            raise RuntimeError("The square witness does not attain the reported bound.")
        counts.append(count)
        maps.append(mapping)
    return counts, maps


def square_extrema(observed, reference, sides, selected, atol):
    rows = coefficient_candidates(np.sort(observed, axis=1), np.sort(reference, axis=1), atol)
    cols = coefficient_candidates(np.sort(observed.T, axis=1), np.sort(reference.T, axis=1), atol)
    if min(map(len, rows + cols)) == 0:
        raise UnresolvedBounds("no_feasible_mapping")
    ambiguous = sum(len(domain) > 1 for domain in rows + cols)
    if not ambiguous:
        mapping = np.array([[domain[0] for domain in row_or_col] for row_or_col in (rows, cols)])
        if not _check_square_witness(observed, reference, mapping, atol):
            raise UnresolvedBounds("no_feasible_mapping")
        count = crossing_count(sides, np.column_stack((mapping[0, selected[:, 0]], mapping[1, selected[:, 1]])))
        return [count, count], [mapping, mapping], ambiguous
    if sum(map(len, rows)) * sum(map(len, cols)) > MAX_SQUARE_COMPARISONS:
        raise UnresolvedBounds("square_search_size_limit")
    counts, maps = _square_program(observed, reference, rows, cols, sides, selected, atol)
    return counts, maps, ambiguous


def _selection(values, selected, form):
    if form == "square" and selected is None:
        raise ValueError("A square audit requires the selected observed (row, column) positions.")
    positions = np.arange(len(values)) if selected is None else np.asarray(selected)
    target_shape = (len(positions), 2) if form == "square" and positions.ndim == 2 else None
    valid_shape = positions.shape == target_shape if form == "square" else positions.ndim == 1
    if (not valid_shape or positions.size == 0 or not np.issubdtype(positions.dtype, np.integer)
            or (positions < 0).any() or (positions >= len(values)).any()
            or len(np.unique(positions, axis=0)) != len(positions)):
        raise ValueError("Use distinct, zero-based selected positions in the observed export.")
    return positions


def audit_laterality(values, reference, roi_ids, hemispheres, *, form, selected=None,
                     manifest=None, require_manifest=False, decimals=10, atol=0.0):
    """Certify the crossing majority for a declared set of observed positions."""
    check_tolerance(atol)
    sides = np.asarray(hemispheres)
    identifiers = [str(roi) for roi in roi_ids]
    if (sides.shape != (len(identifiers),) or not np.isin(sides, ["L", "R", "M"]).all()
            or not identifiers or len(set(identifiers)) != len(identifiers)):
        raise ValueError("Supply a distinct ROI ID and an L, R, or M label for each reference region.")
    values = np.asarray(values, dtype=float)
    if form == "square":
        if values.shape != (len(sides), len(sides)):
            raise ValueError("The ROI list must describe both square export axes.")
    elif form != "packed" or values.ndim != 1 or not len(values):
        raise ValueError("Use a square matrix or a nonempty packed coefficient vector.")
    positions = _selection(values, selected, form)
    m = len(positions)
    threshold = m // 2 + 1
    binding = "unbound"
    if manifest is not None or require_manifest:
        reason = "missing_reference_manifest" if manifest is None else check_manifest(reference, identifiers, manifest, atol)
        if reason:
            return Laterality("unresolved", reason, m, threshold, reference_binding="rejected")
        binding = "bound"
    if reference is None:
        return Laterality("unresolved", "no_labeled_reference", m, threshold, reference_binding=binding)
    if not np.isfinite(values).all():
        return Laterality("unresolved", "incomplete_export", m, threshold, reference_binding=binding)
    target = read_reference(reference, decimals, atol)
    if target.shape != (len(sides), len(sides)):
        raise ValueError("The ROI list must describe the reference axes.")
    observed = values if atol else encoded(values, decimals)
    solve = square_extrema if form == "square" else packed_extrema
    try:
        (low, high), (map_low, map_high), ambiguous = solve(observed, target, sides, positions, atol)
    except UnresolvedBounds as exc:
        return Laterality("unresolved", str(exc), m, threshold, reference_binding=binding)
    if not 0 <= low <= high <= m:
        raise RuntimeError("The solution violates the bounds for the selected positions.")
    status = bounded_decision(low, high, threshold)
    reason = "majority_agrees_across_admissible_maps" if status != "unresolved" else "majority_changes_across_admissible_maps"
    return Laterality(status, reason, m, threshold, low, high, map_low, map_high, ambiguous, binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("square", "packed"))
    parser.add_argument("--values", required=True, type=Path, help="Observed NumPy .npy export.")
    parser.add_argument("--roi-table", required=True, type=Path, help="Ordered reference ROI TSV with hemisphere L, R or M.")
    parser.add_argument("--reference", type=Path, help="Labeled same-source reference matrix in ROI-table order.")
    parser.add_argument("--selected", type=Path, help="Square (row, column) positions or packed column indices as .npy.")
    parser.add_argument("--decimals", type=int, default=10)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--require-reference-proof", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        table = read_roi_table(args.roi_table)
        result = audit_laterality(
            np.load(args.values, allow_pickle=False),
            None if args.reference is None else np.load(args.reference, allow_pickle=False),
            [row["atlas_id"] for row in table], [row["hemisphere"] for row in table],
            form=args.format, selected=None if args.selected is None else np.load(args.selected, allow_pickle=False),
            manifest=None if args.reference_manifest is None else json.loads(args.reference_manifest.read_bytes()),
            require_manifest=args.require_reference_proof, decimals=args.decimals, atol=args.atol)
    except ImportError:
        parser.error("Laterality optimization requires lexis-anatomy[laterality].")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    report = asdict(result)
    for key in ("minimum_mapping", "maximum_mapping"):
        if report[key] is not None:
            report[key] = report[key].tolist()
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(payload, end="")
    else:
        args.out.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
