# LEXIS

LEXIS audits the link between a connectivity feature and its brain-region IDs. It checks square Pearson correlation matrices and vectors of selected region pairs. The report includes the anatomical mapping that the reference supports or an explicit unresolved status. It can run between feature extraction and anatomical reporting as a command-line step.

## Install

Use Python 3.10 or later. The wheel works across operating systems.

```sh
python -m pip install lexis_anatomy-2.2.0-py3-none-any.whl
```

Install the `native` extra to audit XCP-D 4S156 or YaleNeuroConnect Shen268 exports directly. These commands assume the working directory contains the downloaded wheel.

```sh
python -m pip install "lexis_anatomy-2.2.0-py3-none-any.whl[native]"
```

The [v2.2.0 release](https://github.com/AbuHamdah/lexis-anatomy/releases/tag/v2.2.0) contains the wheel and source archive. Example scripts are in the repository and source archive. From a source checkout, `python -m pip install ".[native,laterality]"` installs the optional dependencies for all three commands.

## Square and packed exports

The general command accepts NumPy `.npy` arrays and a UTF-8, tab-separated ROI table with a `roi_index` column (consecutive integers starting at zero) and `atlas_id` column (unique atlas IDs). A full square export can supply a two-row integer lookup giving the stated ROI positions of the rows and columns. Its default is the ROI table's order on both axes. A packed export must supply an integer array of two ROI positions per feature column.

Build and audit the synthetic example from a source checkout. Each command fits on one line for use in Windows PowerShell or a POSIX shell.

```sh
python examples/make_example.py example-audit
python -m lexis_anatomy square --values example-audit/joint-permutation.npy --roi-table example-audit/rois.tsv --reference example-audit/reference.npy --reference-manifest example-audit/manifest.json --require-reference-proof
python -m lexis_anatomy packed --values example-audit/packed-permutation.npy --declared example-audit/packed-declared.npy --roi-table example-audit/rois.tsv --reference example-audit/reference.npy --reference-manifest example-audit/manifest.json --require-reference-proof
python -m lexis_anatomy square --values example-audit/joint-permutation.npy --roi-table example-audit/rois.tsv --require-reference-proof
```

The square example returns `corrected` with atlas IDs `[37, 11, 49, 23]` for each axis. The packed example returns `corrected` with one atlas-ID pair per input column. The last example returns `unresolved` with no structural alert since the joint permutation preserves symmetry and the diagonal.

| Decision | Meaning |
| --- | --- |
| `verified` | Under the supplied reference and comparison bound, the entire inferred lookup agrees with the declaration. |
| `corrected` | One supported lookup differs from the declaration. Inspect the returned atlas IDs before using them. |
| `unresolved` | The input lacks the required evidence, the reference binding fails, multiple local matches remain, or the full export disagrees. |

`--out` writes a JSON report. With `--require-verified`, the command returns exit code 3 for a corrected, unresolved, or structurally flagged input. It returns 0 for an unflagged verified lookup with a valid binding. Invalid usage or malformed inputs produce an error. Without the gate, either CLI can be used to collect decision reports for manual review. `lexis-audit` is an alias for `python -m lexis_anatomy`.

For strictly matched exports, set `--decimals` to the declared serialization precision. For independently serialized Pearson values, choose the absolute bound `--atol` using source specifications or a pilot separate from evaluation. The manifest caps the allowed bound. `lexis_anatomy.make_manifest` records the ordered ROI IDs, the reference array digest, and the versioned source and atlas digests. Issue it from a trusted extraction or reconstruction. `--manifest-sha256` optionally checks the archived manifest digest before use.

## Native workflow example

LEXIS rebuilds a Pearson reference from the separately released, labeled ROI series and the published atlas table. The command checks the table against the atlas image, compares coefficients in the matrix's declared storage order, and emits the input hashes, retained ROI IDs, decision and source binding. Yale matrices use Fisher-z values and are back-transformed. The reported check applies to the estimable subset. The presets use absolute bounds of `1e-10` Pearson r for XCP-D and `2e-5` for Yale, with at least 30 shared finite frames per evaluated pair.

```sh
python examples/field_sources.py download --plan examples/native-roster.json --cache native-cache
python examples/run_native_workflow.py --cache native-cache --out native-audit
```

The example retrieves the same 24 public derivatives from [ds006623 v1.0.0](https://doi.org/10.18112/openneuro.ds006623.v1.0.0) and [ds007286 v1.0.7](https://doi.org/10.18112/openneuro.ds007286.v1.0.7). The downloader verifies pinned Git and Git-annex objects. The runner verifies the receipt for every input and calls `python -m lexis_anatomy.native` with `--require-verified`. Expected output is 12 verified files per pipeline and a JSON report per run. Use `python -m lexis_anatomy.native --help` for single-run arguments. `lexis-native-audit` is an alias for the same command. The examples retrieve public files from their custodians and the distribution contains no participant data.

## Bounds on interhemispheric crossings

Install the `laterality` extra to use the optimization command. The ROI table also needs a `hemisphere` field containing `L`, `R`, or `M` for midline. Supply the selected observed positions as a NumPy integer array. Square exports need pairs of zero-based row and column positions. Packed exports take a vector of zero-based feature positions and default to the complete input. The audit always uses the full supplied export to constrain the maps.

    python -m pip install "lexis_anatomy-2.2.0-py3-none-any.whl[laterality]"
    python examples/make_example.py example-audit
    python -m lexis_anatomy.laterality packed --values example-audit/crossing-packed.npy --roi-table example-audit/rois.tsv --reference example-audit/crossing-reference.npy --reference-manifest example-audit/crossing-manifest.json --require-reference-proof

The synthetic export contains two tied coefficients. One admissible reference pair crosses the hemispheres. The other stays within a hemisphere. The global assignment therefore gives exactly one crossing in the two positions. Adding `--selected example-audit/crossing-one-position.npy` gives the interval zero to one for the first position, and the majority remains unresolved.

The JSON contains the minimum and maximum crossing counts, the strict majority threshold, and a witness map for each endpoint. Witness maps use zero-based indices into the reference ROI table. A strict majority requires more than half of the selected positions to cross. Midline endpoints contribute zero. Agreement uses the declared decimal tokens or an absolute Pearson tolerance when requested. Bounds are conditional on the reference, the verified manifest in strict mode, and the supplied representation. Packed features use distinct unordered pairs. Square exports enforce shared row and column assignments and check every coefficient. Missing evidence, no feasible map, and uncertified optimization have separate reasons and no reported endpoints.

## Scope

Symmetry and diagonal checks can expose structural changes. A joint row-and-column permutation preserves both checks. Side-by-side images can support an anatomical hypothesis where the image has comparable labels and landmarks. A direct numerical comparison with a trustworthy labeled reference can flag disagreement. LEXIS adds a full mapping when every position has a unique supported assignment and reports when the available evidence cannot establish it. A source digest protects the recorded binding. Anatomical validity still depends on the reference's independently established identity, acquisition and atlas. The tool checks the mapping used to interpret a model. It has no classifier training or diagnostic function.

Run the regression tests with `python -m unittest discover -s tests` after installation.
