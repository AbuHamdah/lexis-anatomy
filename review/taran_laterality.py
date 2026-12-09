"""Compute crossing sensitivity over the earlier Taran raster candidate family."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from lexis_anatomy.laterality import bounded_decision, crossing_count, injective_extrema


def read_sources(trace_path, evidence_path, atlas_path):
    trace = json.loads(trace_path.read_bytes())
    evidence = json.loads(evidence_path.read_bytes())
    if trace["source_sha256"] != evidence["input_sha256"]:
        raise ValueError("The two historical analyses do not use the same public sources.")
    if hashlib.sha256(atlas_path.read_bytes()).hexdigest() != evidence["coordinate_table"]["sha256"]:
        raise ValueError("The coordinate table differs from the archived historical audit.")
    coordinates = {}
    with atlas_path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            for role in ("source_released", "source_corrected", "target_fixed"):
                key, x = int(record[role + "_atlas_index_0"]), float(record[role + "_x_mm"])
                if key in coordinates and coordinates[key] != x:
                    raise ValueError("The archived coordinate table gives conflicting region positions.")
                coordinates[key] = x
    if sorted(coordinates) != list(range(264)):
        raise ValueError("The archived coordinates must cover the entire Power atlas.")
    sides = ["L" if coordinates[i] < 0 else "R" if coordinates[i] > 0 else "M" for i in range(264)]
    return trace, evidence, sides


def count(sides, sources, targets):
    return crossing_count(sides, np.column_stack((sources, targets)))


def region_candidates(window, targets, unknown, sides):
    anchors = set(targets[~unknown])
    unique = sorted(set(targets[unknown]))
    if anchors.intersection(unique) or set(map(int, window)) != set(unique):
        raise ValueError("The old target evidence must partition anchored and unresolved target slots.")
    domains = [np.array(sorted({int(entry["atlas_index_0"]) for entry in window[str(j)]}), dtype=int) for j in unique]
    if any(set(d).intersection(anchors) or (d < 0).any() or (d >= len(sides)).any() for d in domains):
        raise ValueError("A target candidate conflicts with an anchored target or atlas range.")
    return unique, domains


def ranges(sides, before, after, targets, unknown, unique, domains):
    contributions = {name: [] for name in ("released", "source_shift", "change")}
    for target, domain in zip(unique, domains, strict=True):
        match = targets == target
        old = np.array([count(sides, before[match], np.full(match.sum(), candidate)) for candidate in domain])
        new = np.array([count(sides, after[match], np.full(match.sum(), candidate)) for candidate in domain])
        for name, scores in (("released", old), ("source_shift", new), ("change", new - old)):
            contributions[name].append(scores)
    old = count(sides, before[~unknown], targets[~unknown])
    new = count(sides, after[~unknown], targets[~unknown])
    fixed = {"released": old, "source_shift": new, "change": new - old}
    output = {}
    for name, costs in contributions.items():
        low, high = injective_extrema(domains, costs, len(sides))
        record = {"bounds": [fixed[name] + low[0], fixed[name] + high[0]],
                  "target_witnesses": [{str(key): int(value) for key, value in zip(unique, witness[1], strict=True)}
                                       for witness in (low, high)]}
        if name != "change":
            record["majority"] = bounded_decision(*record["bounds"], len(targets) // 2 + 1)
        output[name] = record
    return output


def evaluate(trace, evidence, sides):
    selected = trace["figure_5"]["selected_columns"]
    unresolved = trace["figure_5"]["target_profile_unresolved_columns"]
    before, after, targets = np.array([[edge["plotted_source_atlas_index"], edge["new_source_atlas_index"],
                                       edge["target_atlas_index"]] for edge in selected]).T
    unknown = np.isin([edge["column"] for edge in selected], unresolved)
    if len(targets) != 115 or unknown.sum() != 15 or not (after == before + 1).all():
        raise ValueError("The retained features must agree with the original 115-edge reconstruction.")
    raster = trace["row_trace"]["same_cell_layout_comparison"]
    sensitivity = evidence["target_sensitivity"]
    all_results = {}
    for window, candidates in sensitivity["candidate_targets_by_window"].items():
        unique, domains = region_candidates(candidates, targets, unknown, sides)
        result = ranges(sides, before, after, targets, unknown, unique, domains)
        if result["change"]["bounds"] != sensitivity["candidate_ranges_after_minus_before"][window]["contralateral"]:
            raise ValueError(f"The shared-assignment change could not reproduce the prior audit at {window}.")
        all_results[window] = result
    # The previous circular image shift maps an archive target j to image target j-1.
    target_alternative = (targets - 1) % len(sides)
    nominal = {
        "released": {"count": count(sides, before, targets), "common_cell_mae": raster["plotted"]["mae"]},
        "source_shift": {"count": count(sides, after, targets), "common_cell_mae": raster["source_shift"]["mae"]},
        "target_only_shift": {"count": count(sides, before, target_alternative), "common_cell_mae": raster["target_shift"]["mae"]},
    }
    return {"edges": len(targets), "majority_threshold": 58, "unresolved_edges": int(unknown.sum()),
            "ambiguous_target_slots": len(set(targets[unknown])), "processing": "published-raster sensitivity",
            "nominal_layouts": nominal, "ranges_by_target_window": all_results, "source_sha256": trace["source_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(*read_sources(args.trace, args.evidence, args.coordinates))
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False, default=lambda value: int(value))
        stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False, default=lambda value: int(value)))
