"""Gate untouched OpenNeuro connectivity exports through the installed LEXIS command."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


SOURCES = {
    "ds006623": ("xcp-d-4s156", "4s-atlas.tsv", "4s-atlas.nii.gz"),
    "ds007286": ("yale-shen268", "shen-networks.csv", "shen-atlas.nii.gz"),
}


def checked_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source does not match the acquisition receipt: {path.name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory prepared by field_sources.py.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    receipt = json.loads((args.cache / "sources.json").read_text(encoding="utf-8"))
    atlases = {name: checked_file(args.cache / "atlases" / name, info["sha256"])
               for name, info in receipt["atlases"].items()}
    args.out.mkdir(parents=True, exist_ok=True)
    by_source = {key: Counter() for key in SOURCES}
    versions = set()
    runs = []
    for run in receipt["runs"]:
        dataset, participant = run["dataset"], run["participant"]
        if Path(participant).name != participant or not participant.startswith("sub-"):
            raise ValueError("Invalid participant ID in the acquisition receipt.")
        format_name, atlas_table, atlas_image = SOURCES[dataset]
        paths = {name: checked_file(args.cache / file["path"], file["sha256"])
                 for name, file in run["files"].items()}
        report_path = args.out / f"{dataset}-{participant}.json"
        audit = subprocess.run([sys.executable, "-I", "-m", "lexis_anatomy.native", format_name,
                                "--matrix", str(paths["matrix"]),
                                "--timeseries", str(paths["timeseries"]), "--atlas-table", str(atlases[atlas_table]),
                                "--atlas-image", str(atlases[atlas_image]), "--snapshot", run["snapshot_commit"],
                                "--out", str(report_path), "--require-verified"], check=False)
        if audit.returncode not in (0, 3):
            raise RuntimeError(f"Could not audit {dataset}/{participant}: exit {audit.returncode}")
        data = json.loads(report_path.read_text(encoding="utf-8"))
        result = data["audit"]
        by_source[dataset]["files"] += 1
        by_source[dataset]["passed"] += audit.returncode == 0
        versions.add(data["lexis_version"])
        runs.append({"dataset": dataset, "participant": participant, "exit_code": audit.returncode,
                     "status": result["status"], "flagged": result["flagged"], "binding": data["reference_binding"],
                     "retained_rois": len(data["retained_roi_ids"]),
                     "max_abs_pearson_difference_off_diagonal": data["max_abs_pearson_difference_off_diagonal"]})
        print(f"{dataset}/{participant} {result['status']} (exit {audit.returncode})", flush=True)

    summary = {"lexis_versions": sorted(versions), "summary": by_source, "runs": runs}
    (args.out / "workflow-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 3 if any(run["exit_code"] for run in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
