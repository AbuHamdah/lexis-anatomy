"""Create a small connectivity fixture without participant data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lexis_anatomy import make_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    atlas_ids = [11, 23, 37, 49]
    source = np.array([[1, .1, -.2, .3], [.1, 1, .5, .2], [-.2, .5, 1, -.3], [.3, .2, -.3, 1]])
    order = [2, 0, 3, 1]
    packed_pairs = np.column_stack(np.tril_indices(len(atlas_ids), -1))[:, ::-1]
    packed_order = [1, 0, 4, 3, 5, 2]
    arrays = {
        "reference": source,
        "joint-permutation": source[np.ix_(order, order)],
        "packed-declared": packed_pairs,
        "packed-permutation": source[tuple(packed_pairs[packed_order].T)],
    }
    for name, array in arrays.items():
        np.save(args.out / f"{name}.npy", array, allow_pickle=False)
    roi_table = "roi_index\tatlas_id\n" + "".join(f"{i}\t{roi}\n" for i, roi in enumerate(atlas_ids))
    (args.out / "rois.tsv").write_bytes(roi_table.encode())
    manifest = make_manifest(source, atlas_ids, {
        "snapshot": "synthetic-v1", "atlas": "synthetic-four-regions",
        "sha256": {"ordered_roi_table": hashlib.sha256(roi_table.encode()).hexdigest()},
    })
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
