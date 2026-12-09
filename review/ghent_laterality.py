"""Commit, audit, then score crossing claims on the original Ghent cases."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from lexis_anatomy import audit, laterality, native
from lexis_anatomy.reference import make_manifest


GROUPS = {
    "square_twin_clean": "Exact twins, square",
    "square_twin_joint": "Exact twins, square",
    "packed_twin_swap": "Exact twins, packed",
    "selected_rounded_5": "Packed, 5 decimals",
    "selected_rounded_6": "Packed, 6 decimals",
    "selected_rounded_7": "Packed, 7 decimals",
    "square_clean": "Unique controls, square",
    "selected_clean": "Unique controls, packed",
}
METHODS = ("forced_map", "current_lexis", "crossing_bounds")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def code_receipt():
    folder = Path(__file__).resolve().parent
    return {p.name: digest(p) for p in (folder / "LATERALITY-PROTOCOL.md", Path(__file__),
                                       folder / "native_laterality.py", folder / "taran_laterality.py",
                                       Path(audit.__file__), Path(laterality.__file__), Path(native.__file__))}


def prepare(issued, roi_table, run):
    original = read(issued / "issuance.json")
    manifest_file = issued / "public" / "manifest.json"
    original_sha = digest(manifest_file)
    if original_sha != original["manifest_sha256"]:
        raise ValueError("The original public case issuance digest differs.")
    available = {case["id"]: case for case in read(manifest_file)["cases"]}
    fold_info = rows(issued / "ghent-folds.tsv")
    selection = rows(issued / "ghent-model-columns.tsv")
    fold_positions = {str(fold): [row for row in selection if int(row["fold"]) == fold] for fold in range(1, 5)}

    entries = []
    for participant in fold_info:
        held_out = fold_positions[participant["assessment_fold"]]
        if [int(row["model_column"]) for row in held_out] != list(range(115)):
            raise ValueError("The original selection order must include 115 unique column positions.")
        square = [[int(row["extraction_row"]), int(row["extraction_column"])] for row in held_out]
        packed = [int(row["feature_column"]) for row in held_out]
        for scenario in GROUPS:
            case = hashlib.sha256(f"LEXIS-Ghent-cases-1/{participant['participant_id']}/{scenario}".encode()).hexdigest()[:20]
            if case not in available:
                raise ValueError(f"The original opaque case was not issued: {case}")
            form = available[case]["format"]
            positions = square if form == "square" else packed if scenario == "packed_twin_swap" else list(range(115))
            entries.append({"id": case, "form": form, "positions": positions})
    if len(entries) != 192 or len({case["id"] for case in entries}) != 192:
        raise ValueError("The original fold roster must supply 192 distinct cases.")
    run.mkdir(parents=True, exist_ok=True)
    write(run / "jobs.json", sorted(entries, key=lambda task: task["id"]))
    write(run / "protocol-lock.json", {
        "code_sha256": code_receipt(), "original_manifest_sha256": original_sha,
        "original_key_sha256": original["private_key_sha256"], "jobs_sha256": digest(run / "jobs.json"),
        "roi_table_sha256": digest(roi_table), "feature_columns_sha256": digest(issued / "ghent-model-columns.tsv"),
        "folds_sha256": digest(issued / "ghent-folds.tsv"), "threshold": 58,
        "committed_utc": datetime.now(timezone.utc).isoformat(),
        "software": {p: version(p) for p in ("numpy", "scipy", "lexis-anatomy")},
    })


def endpoint_pairs(form, mapping, positions):
    lookup = np.asarray(mapping)
    if form == "packed":
        return lookup[positions]
    return np.column_stack((lookup[0, positions[:, 0]], lookup[1, positions[:, 1]]))


def roi_records(path):
    roi_rows = audit.read_roi_table(path)
    ids = [row["atlas_id"] for row in roi_rows]
    sides = [{"LH": "L", "RH": "R"}[row["hemisphere"]] for row in roi_rows]
    if any((float(row["mni_x_mm"]) < 0) != (side == "L") for row, side in zip(roi_rows, sides, strict=True)):
        raise ValueError("An original Ghent hemisphere label disagrees with signed MNI x.")
    return ids, sides


def verify_lock(issued, roi_table, run):
    commitment = read(run / "protocol-lock.json")
    paths = {
        "jobs_sha256": run / "jobs.json", "roi_table_sha256": roi_table,
        "original_manifest_sha256": issued / "public" / "manifest.json",
        "feature_columns_sha256": issued / "ghent-model-columns.tsv", "folds_sha256": issued / "ghent-folds.tsv",
    }
    if commitment["code_sha256"] != code_receipt() or any(commitment[key] != digest(p) for key, p in paths.items()):
        raise ValueError("Code or inputs differ from the frozen protocol.")
    return commitment


def predict(issued, roi_table, run):
    commitment = verify_lock(issued, roi_table, run)
    ids, sides = roi_records(roi_table)
    public = issued / "public"
    manifest = read(public / "manifest.json")
    by_id = {case["id"]: case for case in manifest["cases"]}
    verified_bytes = set()
    decisions = {}
    for job in read(run / "jobs.json"):
        form = job["form"]
        positions = np.asarray(job["positions"])
        case = by_id[job["id"]]
        for filename in (case["reference"], case["export"]):
            if filename not in verified_bytes and digest(public / filename) != manifest["files"][filename]:
                raise ValueError(f"An original case input changed: {filename}")
            verified_bytes.add(filename)
        reference = np.load(public / case["reference"], allow_pickle=False)
        with np.load(public / case["export"], allow_pickle=False) as export:
            observed, declared = export["observed"], export["declared"]
        precision = case["precision"]
        original = (observed, reference, declared) if form == "square" else (observed, declared, len(ids), reference)
        matcher = audit.audit_square if form == "square" else audit.audit_packed
        record = {}
        for method, force in (("forced_map", True), ("current_lexis", False)):
            verdict = matcher(*original, decimals=precision, force_unique=force)
            count = None
            if verdict.mapping is not None:
                count = laterality.crossing_count(sides, endpoint_pairs(form, verdict.mapping, positions))
            record[method] = {"minimum": count, "maximum": count, "reason": verdict.reason}

        receipt = make_manifest(reference, ids, {
            "snapshot": "OpenNeuro ds005577 v1.0.0, original Ghent benchmark",
            "atlas": "Schaefer 100, seven networks",
            "sha256": {"issued_reference": manifest["files"][case["reference"]], "roi_table": commitment["roi_table_sha256"]},
        })
        result = laterality.audit_laterality(observed, reference, ids, sides, form=form, selected=positions,
                                            manifest=receipt, require_manifest=True, decimals=precision)
        record["crossing_bounds"] = {"minimum": result.minimum, "maximum": result.maximum, "reason": result.reason,
                                     "ambiguous_domains": result.ambiguous_domains}
        if result.minimum_mapping is not None:
            record["crossing_bounds"]["witnesses_sha256"] = [
                hashlib.sha256(np.asarray(mapping, dtype="<i8").tobytes()).hexdigest()
                for mapping in (result.minimum_mapping, result.maximum_mapping)]
        decisions[job["id"]] = record
    write(run / "predictions.json", decisions)
    write(run / "predictions-lock.json", {"predictions_sha256": digest(run / "predictions.json"),
                                         "protocol_sha256": digest(run / "protocol-lock.json")})


def outcome(record, truth, threshold):
    low, high = record["minimum"], record["maximum"]
    if low is None:
        return "unresolved"
    decision = laterality.bounded_decision(low, high, threshold)
    if decision == "unresolved":
        return decision
    return "correct" if (decision == "crossing_majority") == (truth >= threshold) else "wrong"


def tally(cases, threshold):
    counts = {"cases": len(cases), "planted_majority": sum(r["truth"] >= threshold for r in cases)}
    for method in METHODS:
        verdicts = [r[method]["outcome"] for r in cases]
        counts[method] = {name: verdicts.count(name) for name in ("correct", "wrong", "unresolved")}
        counts[method]["exact_count"] = sum(r[method]["minimum"] == r["truth"] == r[method]["maximum"] for r in cases)
    bounds = [r["crossing_bounds"] for r in cases if r["crossing_bounds"]["minimum"] is not None]
    widths = [r["maximum"] - r["minimum"] for r in bounds]
    counts["crossing_bounds"].update(
        intervals=len(bounds),
        width_range=[min(widths), max(widths)] if widths else None,
        width_median=float(np.median(widths)) if widths else None,
        covered=sum(r["crossing_bounds"]["minimum"] <= r["truth"] <= r["crossing_bounds"]["maximum"]
                    for r in cases if r["crossing_bounds"]["minimum"] is not None),
        gains_vs_current=sum(r["current_lexis"]["minimum"] is None and r["crossing_bounds"]["outcome"] == "correct"
                             for r in cases),
        gains_with_nonzero_width=sum(r["current_lexis"]["minimum"] is None and r["crossing_bounds"]["outcome"] == "correct"
                                     and r["crossing_bounds"]["minimum"] < r["crossing_bounds"]["maximum"] for r in cases),
    )
    return counts


def score(issued, roi_table, run):
    commitment = verify_lock(issued, roi_table, run)
    lock = read(run / "predictions-lock.json")
    if (lock["predictions_sha256"] != digest(run / "predictions.json")
            or lock["protocol_sha256"] != digest(run / "protocol-lock.json")):
        raise ValueError("The predictions were changed after commitment.")
    private_path = issued / "private" / "key.json"
    if commitment["original_key_sha256"] != digest(private_path):
        raise ValueError("The original scoring key digest differs.")
    key = read(private_path)["cases"]
    predictions = read(run / "predictions.json")
    _, sides = roi_records(roi_table)
    threshold = commitment["threshold"]
    records = []
    for case in read(run / "jobs.json"):
        case_id = case["id"]
        truth = laterality.crossing_count(sides, endpoint_pairs(case["form"], key[case_id]["true_mapping"],
                                                                  np.asarray(case["positions"])))
        row = {"id": case_id, "scenario": key[case_id]["scenario"], "truth": truth}
        for method, record in predictions[case_id].items():
            row[method] = {**record, "outcome": outcome(record, truth, threshold)}
        records.append(row)
    output = {
        group: tally([row for row in records if GROUPS[row["scenario"]] == group], threshold)
        for group in dict.fromkeys(GROUPS.values())
    }
    exact = [r for r in records if GROUPS[r["scenario"]].startswith("Exact twins")]
    output["All 72 exact ambiguities"] = tally(exact, threshold)
    output["All rounded cases"] = tally([r for r in records if "rounded" in r["scenario"]], threshold)
    output["All cases"] = tally(records, threshold)
    write(run / "score-by-case.json", records)
    write(run / "ghent-laterality-summary.json", output)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "predict", "score"))
    parser.add_argument("--issued", type=Path, required=True)
    parser.add_argument("--roi-table", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "predict": predict, "score": score}[args.step](args.issued, args.roi_table, args.run)
