"""Check crossing claims on native matrix exports and packed projections."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from lexis_anatomy.laterality import audit_laterality, crossing_count
from lexis_anatomy.native import prepare_native


SOURCES = {
    "ds006623": ("xcp-d-4s156", "4s-atlas.tsv", "4s-atlas.nii.gz"),
    "ds007286": ("yale-shen268", "shen-networks.csv", "shen-atlas.nii.gz"),
}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"An original native input differs from its acquisition receipt: {path.name}")
    return path


def atlas_hemispheres(path):
    image = nib.load(path)
    labels = np.asanyarray(image.dataobj)
    if labels.ndim == 4 and labels.shape[-1] == 1:
        labels = labels[..., 0]
    if labels.ndim != 3:
        raise ValueError("An atlas must be a three-dimensional label volume.")
    indices = np.argwhere(labels > 0)
    ids = labels[tuple(indices.T)].astype(int)
    world_x = nib.affines.apply_affine(image.affine, indices)[:, 0]
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=world_x)
    return {int(i): ("L" if sums[i] / counts[i] < -1 else "R" if sums[i] / counts[i] > 1 else "M")
            for i in np.flatnonzero(counts)}


def evaluate(cache, roster):
    atlas = {name: checked(cache / "atlases" / name, info["sha256"])
             for name, info in roster["atlases"].items()}
    sides_by_atlas = {image: atlas_hemispheres(atlas[image]) for _, _, image in SOURCES.values()}
    for run in roster["runs"]:
        dataset = run["dataset"]
        fmt, table, image = SOURCES[dataset]
        files = {key: checked(cache / value["path"], value["sha256"]) for key, value in run["files"].items()}
        header, prepared = prepare_native(fmt, files["timeseries"], files["matrix"],
                                          atlas[table], atlas[image], run["snapshot_commit"])
        if prepared is None:
            raise ValueError("The issued native run lacks a complete estimable reference.")
        observed, reference, declared, identifiers, binding = prepared
        if not np.array_equal(declared[0], declared[1]):
            raise ValueError("This transport protocol requires shared declared order on the square axes.")
        sides = [sides_by_atlas[image][roi] for roi in identifiers]
        positions = np.column_stack(np.tril_indices(len(identifiers), -1))
        seed = hashlib.sha256(f"LEXIS-laterality-transport-v1|{dataset}|{run['participant']}".encode()).digest()
        chosen = np.random.default_rng(int.from_bytes(seed[:8], "little")).choice(len(positions), 115, replace=False)
        selected = positions[chosen]
        reference_pairs = np.column_stack((declared[0, selected[:, 0]], declared[1, selected[:, 1]]))
        truth = crossing_count(sides, reference_pairs)
        packed = observed[tuple(selected.T)]
        for form, values, scoring_positions in (("square", observed, selected), ("packed", packed, None)):
            bounds = audit_laterality(values, reference, identifiers, sides, form=form, selected=scoring_positions,
                                      manifest=binding, require_manifest=True, atol=header["comparison_atol_pearson_r"])
            yield {"dataset": dataset, "format": form, "selected_count": 115, "stored_order_crossings": truth,
                   "minimum": bounds.minimum, "maximum": bounds.maximum, "status": bounds.status,
                   "reason": bounds.reason, "reference_binding": bounds.reference_binding,
                   "midline_rois": sides.count("M"), "matrix_sha256": header["input_sha256"]["native_matrix"]}


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[f"{record['dataset']}:{record['format']}"].append(record)
    reports = {}
    for key, values in groups.items():
        spans = [v["maximum"] - v["minimum"] for v in values if v["minimum"] is not None]
        resolved = [v for v in values if v["status"] != "unresolved"]
        right = sum((v["status"] == "crossing_majority") == (v["stored_order_crossings"] >= 58) for v in resolved)
        reports[key] = {"runs": len(values), "intervals": len(spans),
                        "cover": sum(v["minimum"] <= v["stored_order_crossings"] <= v["maximum"]
                                     for v in values if v["minimum"] is not None),
                        "exact": sum(v["minimum"] == v["maximum"] == v["stored_order_crossings"] for v in values),
                        "correct": right, "wrong": len(resolved) - right, "unresolved": len(values) - len(resolved),
                        "width_range": [min(spans), max(spans)] if spans else None}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.cache / "sources.json").read_text(encoding="utf-8"))
    results = list(evaluate(args.cache, source))
    report = summarize(results)
    if len(results) != 48 or any(stats["runs"] != 12 for stats in report.values()):
        raise ValueError("The native roster must contribute 12 exports for each source and form.")
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"summary": report, "runs": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))
