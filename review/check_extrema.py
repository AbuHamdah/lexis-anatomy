"""Cross-check the saved extrema using exact-bin counts and exhaustive enumeration."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import permutations, product
import json
from math import factorial, prod
from pathlib import Path

import numpy as np


def packed_check(observed, reference, selected, sides):
    i, j = np.tril_indices(len(sides), -1)
    totals = Counter(reference[i, j].tolist())
    crossing = Counter(reference[i[sides[i]*sides[j] == -1], j[sides[i]*sides[j] == -1]].tolist())
    for token, quantity in Counter(observed.tolist()).items():
        if quantity > totals[token]:
            raise ValueError("A packed exact-bin case is infeasible.")
    sizes = Counter(observed[selected].tolist())
    return (sum(max(0, n - (totals[token] - crossing[token])) for token, n in sizes.items()),
            sum(min(n, crossing[token]) for token, n in sizes.items()))


def axis_permutations(observed, reference):
    left, right = defaultdict(list), defaultdict(list)
    for k, values in enumerate(np.sort(observed, axis=1)):
        left[tuple(values)].append(k)
    for k, values in enumerate(np.sort(reference, axis=1)):
        right[tuple(values)].append(k)
    if set(left) != set(right) or any(len(left[k]) != len(right[k]) for k in left):
        raise ValueError("A square exact-bin case has unequal profile multiplicities.")
    if prod(factorial(len(options)) for options in right.values()) > 1000:
        raise ValueError("The independent square enumerator exceeds its validation budget.")
    for option in product(*(permutations(right[token]) for token in left)):
        lookup = np.empty(len(observed), dtype=int)
        for locations, match in zip(left.values(), option, strict=True):
            lookup[locations] = match
        yield lookup


def square_check(observed, reference, selected, sides):
    counts = []
    cols = list(axis_permutations(observed.T, reference.T))
    for row in axis_permutations(observed, reference):
        for col in cols:
            if np.array_equal(observed, reference[np.ix_(row, col)]):
                counts.append(int(np.sum(sides[row[selected[:, 0]]] * sides[col[selected[:, 1]]] == -1)))
    return min(counts), max(counts)


def ghent_check(issued, roi_table, predictions):
    with roi_table.open(encoding="utf-8", newline="") as stream:
        sides = np.sign([float(row["mni_x_mm"]) for row in csv.DictReader(stream, delimiter="\t")])
    archive = issued / "public"
    by_id = {row["id"]: row for row in json.loads((archive/"manifest.json").read_bytes())["cases"]}
    saved = json.loads((predictions/"predictions.json").read_bytes())
    tally = Counter()
    for job in json.loads((predictions/"jobs.json").read_bytes()):
        row = by_id[job["id"]]
        scale = 10**row["precision"]
        reference = np.rint(np.load(archive/row["reference"], allow_pickle=False) * scale).astype(np.int64)
        with np.load(archive/row["export"], allow_pickle=False) as export:
            observed = np.rint(export["observed"] * scale).astype(np.int64)
        evaluate = square_check if job["form"] == "square" else packed_check
        bounds = evaluate(observed, reference, np.asarray(job["positions"]), sides)
        answer = saved[job["id"]]["crossing_bounds"]
        if bounds != (answer["minimum"], answer["maximum"]):
            raise ValueError(f"Independent extrema disagree for case {job['id']}.")
        tally[job["form"]] += 1
    return dict(tally)


def taran_check(root, result):
    with (root/"taran-column-provenance.tsv").open(encoding="utf-8", newline="") as stream:
        coord = {int(row["target_fixed_atlas_index_0"]): float(row["target_fixed_x_mm"])
                 for row in csv.DictReader(stream, delimiter="\t")}
    signs = np.sign([coord[i] for i in range(264)])
    trace = json.loads((root/"taran_figure2_trace_results.json").read_bytes())["figure_5"]
    archive = json.loads((root/"taran_extended_evidence.json").read_bytes())["target_sensitivity"]
    done = json.loads(result.read_bytes())["ranges_by_target_window"]
    before, after, targets = np.array([[v["plotted_source_atlas_index"], v["new_source_atlas_index"],
                                       v["target_atlas_index"]] for v in trace["selected_columns"]]).T
    feasible_counts = {}
    for window, candidates in archive["candidate_targets_by_window"].items():
        keys = list(candidates)
        domains = [[r["atlas_index_0"] for r in candidates[k]] for k in keys]
        bound_matrix = []
        for assignments in product(*domains):
            if len(set(assignments)) != len(keys):
                continue
            assigned = dict(zip(map(int, keys), assignments, strict=True))
            target_sign = signs[[assigned.get(t, t) for t in targets]]
            b = int(np.sum(signs[before] * target_sign == -1))
            a = int(np.sum(signs[after] * target_sign == -1))
            bound_matrix.append((b, a, a-b))
        results = np.asarray(bound_matrix)
        for i, name in enumerate(("released", "source_shift", "change")):
            if [int(results[:, i].min()), int(results[:, i].max())] != done[window][name]["bounds"]:
                raise ValueError(f"The raster enumeration disagrees at {window} for {name}.")
        feasible_counts[window] = len(results)
    return feasible_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issued", type=Path, required=True)
    parser.add_argument("--roi-table", type=Path, required=True)
    parser.add_argument("--ghent-results", type=Path, required=True)
    parser.add_argument("--taran-input", type=Path, required=True)
    parser.add_argument("--taran-results", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({
        "Ghent": ghent_check(args.issued, args.roi_table, args.ghent_results),
        "Taran_feasible_maps_by_window": taran_check(args.taran_input, args.taran_results),
    }, indent=2))
