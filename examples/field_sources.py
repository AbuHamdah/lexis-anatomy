"""Freeze and retrieve public native connectivity exports from two release trees."""

import argparse
import gzip
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


SPECS = {
    "ds006623": ("1.0.0", "9c36d2c59d58fbbced4af6d0413d22a6ea5c4880", (
        ("xcp_d_without_GSR_bandpass_output", r"(sub-[A-Za-z0-9]+)/func/\1_task-rest_run-1_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-(mean_timeseries|pearsoncorrelation_relmat)\.tsv"),
    )),
    "ds007286": ("1.0.7", "651de7eb0c882cfbf548718797769199cf4b0a3f", (
        ("roimean_Shen268", r"(sub-[A-Za-z0-9]+)/ses-01/func/\1_ses-01_task-rest_run-01_atlas-shen268_desc-bis_(timeseries)\.tsv"),
        ("MC_Shen268", r"(sub-[A-Za-z0-9]+)/ses-01/func/\1_ses-01_task-rest_run-01_atlas-shen268_desc-bis_(matrix)\.tsv"),
    )),
}
ATLAS_SOURCES = {
    "4s-atlas.tsv": ("https://s3.amazonaws.com/openneuro.org/ds006623/derivatives/xcp_d_without_GSR_bandpass_output/atlases/atlas-4S156Parcels/atlas-4S156Parcels_dseg.tsv", "c148e98d9c128fa73a7cfb6193fcf4b755be4db111e7b837aa470a0e25c9d799"),
    "4s-atlas.nii.gz": ("https://s3.amazonaws.com/openneuro.org/ds006623/derivatives/xcp_d_without_GSR_bandpass_output/atlases/atlas-4S156Parcels/atlas-4S156Parcels_space-MNI152NLin2009cAsym_res-04_dseg.nii.gz", "2cedeaab96df6861aa271998156845700a693be9c0b2aa3dc334219831c30cdd"),
    "shen-atlas.nii.gz": ("https://www.nitrc.org/frs/download.php/7977/shen_2mm_268_parcellation.nii.gz", "7e4b4758a302cb26d43c81df9f59d99c28531445a939f575d5721322dba40ad7"),
    "shen-networks.csv": ("https://www.nitrc.org/frs/download.php/8072/shen_268_parcellation_networklabels.csv", "364cd47a0cd9f0f30dbb5584c6d301f47ff55e4bbaf236a420212c6b18764147"),
}
SHEN_MIRROR = ("https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/"
               "Atlases_and_parcellations/2013_Shen_Constable_NIMG_268_parcellation/")
ATLAS_FALLBACKS = {"shen-atlas.nii.gz": SHEN_MIRROR + "shen_2mm_268_parcellation.nii.gz",
                   "shen-networks.csv": SHEN_MIRROR + "shen_268_parcellation_networklabels.csv"}
SHEN_UNCOMPRESSED_SHA256 = "c3d119b6397e5618368c2cda1dea0b7d8214aad6b38c44f4ee7130691c737d36"
SALT = "LEXIS-native-export-v2"
N_PER_PROJECT = 12


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def plan(repos, exclusions, out):
    excluded = get_json(exclusions)
    rows = []
    for dataset, (version, commit, folders) in SPECS.items():
        repo = repos / f"{dataset}-catalog.git"
        assert git(repo, "rev-parse", "HEAD").decode().strip() == commit
        pairs = {}
        for folder, expression in folders:
            prefix = f"derivatives/{folder}/"
            tree = git(repo, "ls-tree", "-r", "-z", commit, "--", prefix).decode()
            for entry in filter(None, tree.split("\0")):
                header, path = entry.split("\t", 1)
                match = re.fullmatch(expression, path.removeprefix(prefix))
                if match is None:
                    continue
                participant, kind = match.groups()
                bucket = pairs.setdefault(participant, {})
                kind = "timeseries" if "timeseries" in kind else "matrix"
                if kind in bucket:
                    raise ValueError(f"Duplicate asset for {dataset}/{participant}")
                bucket[kind] = {"path": path, "git_blob": header.split()[-1]}
        people = [p for p, assets in pairs.items() if len(assets) == 2 and p not in excluded[dataset]]
        selected = sorted(people, key=lambda p: sha256(f"{SALT}|{dataset}|{p}".encode()))[:N_PER_PROJECT]
        if len(selected) != N_PER_PROJECT:
            raise ValueError(f"Fewer than {N_PER_PROJECT} eligible runs in {dataset}")
        rows.append({"dataset": dataset, "version": version, "commit": commit,
                     "available_after_prior_run_exclusion": len(people),
                     "participants": [{"participant": p, "assets": pairs[p]} for p in selected]})
    write_json(out, {"selection_salt": SALT, "runs_per_source": N_PER_PROJECT,
                     "exclusions": excluded, "datasets": rows})


def fetch(url, size_limit):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "LEXIS reproducibility/2.0"})
            with urlopen(request, timeout=30) as response:
                data = response.read(size_limit + 1)
            if len(data) > size_limit:
                raise ValueError(f"Unexpected size for {url}")
            return data
        except (OSError, HTTPError, URLError):
            if attempt == 2:
                raise


def materialize(dataset, commit, subject, kind, spec, cache):
    relative = quote(spec["path"], safe="/")
    github = f"https://raw.githubusercontent.com/OpenNeuroDatasets/{dataset}/{commit}/{relative}"
    s3 = f"https://s3.amazonaws.com/openneuro.org/{dataset}/{relative}"
    blob = fetch(github, 12_000_000)
    git_hash = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
    if git_hash != spec["git_blob"]:
        raise ValueError(f"The versioned Git payload changed for {relative}")
    annex = re.search(rb"SHA256E?-s(\d+)--([0-9a-f]{64})(?:\.[a-zA-Z0-9.]+)?$", blob.strip())
    folder = cache / dataset / subject
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{kind}.tsv"
    used_url = github
    if annex:
        length, checksum = int(annex[1]), annex[2].decode()
        data = file.read_bytes() if file.exists() else b""
        if len(data) != length or sha256(data) != checksum:
            data = fetch(s3, length)
        if len(data) != length or sha256(data) != checksum:
            raise ValueError(f"Downloaded source fails the annex checksum for {relative}")
        used_url = s3
    else:
        data = blob
    file.write_bytes(data)
    return str(file.relative_to(cache).as_posix()), {"url": used_url, "bytes": len(data), "sha256": sha256(data)}


def matches_atlas(data, name, checksum):
    if sha256(data) == checksum:
        return True
    if name == "shen-atlas.nii.gz" and data.startswith(b"\x1f\x8b"):
        return sha256(gzip.decompress(data)) == SHEN_UNCOMPRESSED_SHA256
    return False


def download(planfile, cache):
    roster = get_json(planfile)
    atlas_dir = cache / "atlases"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    atlas_records = {}
    for name, (url, checksum) in ATLAS_SOURCES.items():
        path = atlas_dir / name
        data = path.read_bytes() if path.exists() else b""
        if not matches_atlas(data, name, checksum):
            try:
                data = fetch(url, 512_000)
            except (OSError, HTTPError, URLError):
                if name not in ATLAS_FALLBACKS:
                    raise
                data = fetch(ATLAS_FALLBACKS[name], 512_000)
        if not matches_atlas(data, name, checksum):
            raise ValueError(f"Atlas checksum changed for {name}")
        path.write_bytes(data)
        atlas_records[name] = {"url": url, "sha256": sha256(data)}
        if name in ATLAS_FALLBACKS:
            atlas_records[name]["mirror"] = ATLAS_FALLBACKS[name]
    tasks = [(data["dataset"], data["commit"], person)
             for data in roster["datasets"] for person in data["participants"]]

    def obtain(task):
        dataset, commit, person = task
        subject = person["participant"]
        files = {}
        for kind, spec in person["assets"].items():
            path, evidence = materialize(dataset, commit, subject, kind, spec, cache)
            files[kind] = {"path": path, "source_path": spec["path"], "git_blob": spec["git_blob"], **evidence}
        print(f"Verified native pair {dataset}/{subject}", flush=True)
        return {"dataset": dataset, "snapshot_commit": commit, "participant": subject, "files": files}

    with ThreadPoolExecutor(max_workers=8) as threads:
        sources = list(threads.map(obtain, tasks))
    write_json(cache / "sources.json", {"roster_sha256": sha256(planfile.read_bytes()),
        "atlases": atlas_records, "runs": sources})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--repos", required=True, type=Path)
    a.add_argument("--excluded", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    b = sub.add_parser("download")
    b.add_argument("--plan", required=True, type=Path)
    b.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        plan(args.repos, args.excluded, args.out)
    else:
        download(args.plan, args.cache)
