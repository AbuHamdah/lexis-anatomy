"""Audit native connectivity TSVs against their separately exported ROI time series."""

import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .audit import Verdict, audit_with_reference, output_dict
from .reference import make_manifest


FORMATS = {
    "xcp-d-4s156": ("4S156", "pearson_r", 1e-10),
    "yale-shen268": ("Shen268", "fisher_z", 2e-5),
}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [[field.strip() for field in row] for row in csv.reader(source, delimiter="\t") if row]
    if rows and all(row[-1] == "" for row in rows):
        rows = [row[:-1] for row in rows]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"Ragged or empty native TSV: {path.name}")
    return rows


def float_rows(rows):
    return np.asarray([[float(value) if value.lower() not in {"n/a", "na", ""} else np.nan
                        for value in row] for row in rows], dtype=float)


def label_index(format_name, metadata, image):
    import nibabel as nib

    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        if format_name == "xcp-d-4s156":
            entries = [(row["label"], int(row["index"])) for row in csv.DictReader(stream, delimiter="\t")]
        else:
            entries = [(f"ROI {int(row['Node']) - 1}", int(row["Node"])) for row in csv.DictReader(stream)]
    lookup = dict(entries)
    image_labels = np.unique(np.asanyarray(nib.load(image).dataobj))
    if (not lookup or len(lookup) != len(entries) or len(lookup) != len(set(lookup.values()))
            or set(image_labels[image_labels > 0]) != set(lookup.values())):
        raise ValueError(f"The {FORMATS[format_name][0]} table disagrees with its volumetric label set.")
    return lookup


def source_tables(format_name, series_path, matrix_path, lookup):
    series_tsv, matrix_tsv = table(series_path), table(matrix_path)
    if len(series_tsv) < 2:
        raise ValueError("The time series contains no frames.")
    if format_name == "xcp-d-4s156":
        series_labels = series_tsv[0]
        series = float_rows(series_tsv[1:])
        col_labels = matrix_tsv[0][1:]
        row_labels = [row[0] for row in matrix_tsv[1:]]
        if matrix_tsv[0][0] != "Node":
            raise ValueError("The XCP-D matrix requires a named Node field.")
        native = float_rows([row[1:] for row in matrix_tsv[1:]])
    else:
        series_labels = series_tsv[0][1:]
        if series_tsv[0][0] != "ROI" or [int(row[0]) for row in series_tsv[1:]] != list(range(len(series_tsv) - 1)):
            raise ValueError("The Yale time-series frame field must be zero-based.")
        series = float_rows([row[1:] for row in series_tsv[1:]])
        native = np.tanh(float_rows(matrix_tsv))
        row_labels = col_labels = [f"ROI {i}" for i in range(len(lookup))]
    names = set(lookup)
    for observed in (series_labels, row_labels, col_labels):
        if len(observed) != len(names) or set(observed) != names:
            raise ValueError("A native export or its time-series table disagrees with atlas identifiers.")
    if native.shape != (len(row_labels), len(col_labels)):
        raise ValueError("The native matrix dimensions disagree with its declared atlas axes.")
    return series, series_labels, native, row_labels, col_labels


def pearson_reference(series):
    """Calculate pairwise Pearson correlations over jointly finite frames."""
    available = np.isfinite(series)
    count = available.sum(axis=0)
    sums = np.where(available, series, 0.0).sum(axis=0)
    means = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
    centered = np.where(available, series - means, 0.0)
    estimable = (count >= 30) & (np.square(centered).sum(axis=0) > 0)
    kept = centered[:, estimable]
    mask = available[:, estimable].astype(float)
    n = mask.T @ mask
    with np.errstate(invalid="ignore", divide="ignore"):
        totals = kept.T @ mask
        ssx = np.square(kept).T @ mask - totals * totals / n
        cross = kept.T @ kept - totals * totals.T / n
        r = cross / np.sqrt(ssx * ssx.T)
    r[n < 30] = np.nan
    r = np.clip((r + r.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(r, 1.0)
    return estimable, r


def prepare_native(format_name, series_path, matrix_path, metadata, image, snapshot):
    """Return a native report header and its evidence in reference order."""
    atlas, scale, atol = FORMATS[format_name]
    lookup = label_index(format_name, metadata, image)
    series, series_labels, native, rows, cols = source_tables(format_name, series_path, matrix_path, lookup)
    reference_order = sorted(lookup, key=lookup.get)
    ordered_series = series[:, [series_labels.index(label) for label in reference_order]]
    keep, reference = pearson_reference(ordered_series)
    retained = [label for label, usable in zip(reference_order, keep, strict=True) if usable]
    ids = [lookup[label] for label in retained]
    paths = {"labeled_timeseries": series_path, "native_matrix": matrix_path,
             "atlas_label_table": metadata, "atlas_label_image": image}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    result = {
        "format": format_name, "atlas": atlas, "snapshot": snapshot, "matrix_input_scale": scale,
        "comparison_atol_pearson_r": atol, "frames": len(series), "full_atlas_size": len(lookup),
        "retained_roi_ids": ids, "excluded_roi_ids": [lookup[label] for label in reference_order if label not in retained],
        "input_sha256": hashes, "reference_binding": "unavailable", "reference_manifest": None,
        "max_abs_pearson_difference_off_diagonal": None,
    }
    if len(retained) < 2 or not np.isfinite(reference).all():
        return result, None

    index = {label: i for i, label in enumerate(retained)}
    row_positions = [i for i, label in enumerate(rows) if label in index]
    col_positions = [j for j, label in enumerate(cols) if label in index]
    declared = np.array([[index[rows[i]] for i in row_positions], [index[cols[j]] for j in col_positions]])
    observed = native[np.ix_(row_positions, col_positions)]
    manifest = make_manifest(reference, ids, {
        "snapshot": snapshot, "atlas": atlas, "format": format_name,
        "sha256": {key: digest for key, digest in hashes.items() if key != "native_matrix"},
    }, max_atol=atol)
    return result, (observed, reference, declared, ids, manifest)


def audit_native(format_name, series_path, matrix_path, metadata, image, snapshot):
    result, prepared = prepare_native(format_name, series_path, matrix_path, metadata, image, snapshot)
    if prepared is None:
        return {**result, "audit": output_dict(Verdict("unresolved", False, "insufficient_estimable_reference"))}
    observed, reference, declared, ids, manifest = prepared
    atol = result["comparison_atol_pearson_r"]
    verdict, binding = audit_with_reference(observed, reference, declared, ids, manifest=manifest,
                                            require_manifest=True, atol=atol)
    different_region = declared[0, :, None] != declared[1, None, :]
    diff = np.abs(observed - reference[np.ix_(*declared)])[different_region]
    result.update(reference_binding=binding, reference_manifest=manifest,
                  max_abs_pearson_difference_off_diagonal=float(np.max(diff)) if np.isfinite(diff).all() else None,
                  audit=output_dict(verdict))
    if verdict.mapping is not None:
        result["audit"]["atlas_ids"] = np.asarray(ids)[verdict.mapping].tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=tuple(FORMATS))
    parser.add_argument("--matrix", required=True, type=Path, help="Native connectivity TSV.")
    parser.add_argument("--timeseries", required=True, type=Path, help="Labeled ROI time-series TSV from the same run.")
    parser.add_argument("--atlas-table", required=True, type=Path)
    parser.add_argument("--atlas-image", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, help="Source version, release identifier, or commit from the acquisition record.")
    parser.add_argument("--out", type=Path, help="Write the JSON report here. Default is standard output.")
    parser.add_argument("--require-verified", action="store_true", help="Exit 3 unless the declared lookup verifies without alerts.")
    args = parser.parse_args()
    try:
        result = audit_native(args.format, args.timeseries, args.matrix, args.atlas_table, args.atlas_image, args.snapshot)
    except ImportError:
        parser.error("Native inspection requires the optional dependencies from lexis-anatomy[native].")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    result["lexis_version"] = version("lexis-anatomy")
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(serialized, end="")
    else:
        args.out.write_text(serialized, encoding="utf-8")
    verdict = result["audit"]
    return 3 if args.require_verified and (verdict["status"] != "verified" or verdict["flagged"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
