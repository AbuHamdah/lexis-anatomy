# LEXIS crossing-count reproduction

This archive reproduces the Ghent crossing-claim comparison, the native format transfer check, and the Taran raster sensitivity analysis. It contains the evaluation code, frozen rules, public source plans, source checksums, and aggregate outputs. It also includes the previous Siegelman audit companion. See analysis/LATERALITY-PROTOCOL.md for the selection and scoring rules.

Use Python 3.13. From the directory where this archive was extracted, install the audit requirements.

    python -m pip install -r requirements.txt

## Ghent

The original input is OpenNeuro ds005577 v1.0.0. If starting from the public MRI files, use a separate Python environment with the versions in baseline/requirements-extraction.txt. The source script fetches and verifies the pinned files for the enrolled participants. The extractor produces their reference connectomes and coordinate records.

    python -m pip install -r baseline/requirements-extraction.txt
    python baseline/ghent_source.py --input-dir ghent-sources
    python baseline/ghent_extract.py --input-dir ghent-sources --out derived --workers 2

Return to the audit environment. Use the same commands when starting with the already extracted Ghent reference directory by replacing derived with its path. The original benchmark code issues the case arrays and scoring key. The laterality commands commit the settings, audit the case arrays, and score with the key in this order.

    python baseline/ghent_benchmark.py issue --derived derived --out issued
    python analysis/ghent_laterality.py prepare --issued issued --roi-table derived/ghent-rois.tsv --run ghent-replay
    python analysis/ghent_laterality.py predict --issued issued --roi-table derived/ghent-rois.tsv --run ghent-replay
    python analysis/ghent_laterality.py score --issued issued --roi-table derived/ghent-rois.tsv --run ghent-replay

Compare ghent-replay/ghent-laterality-summary.json with evidence/ghent-laterality-summary.json. The original run reported 72 correct majority decisions for the 72 exact ambiguities. The stored protocol receipt records the original input and output checksums. A replay can produce a distinct witness among several maps that attain the same endpoint.

## Native format check

Retrieve and verify the 24 prespecified public derivatives. The matrix path checks the native order. The packed analysis projects the same 115 selected positions. The corrected transport runner handles the trailing singleton axis in the XCP-D atlas as documented in its amendment.

    python baseline/field_sources.py download --plan baseline/native-roster.json --cache native-cache
    python analysis/transport/native_laterality.py --cache native-cache --out native-replay.json

Compare the summary with evidence/native-laterality-summary.json. The expected counts are exact on the 24 square exports and the 12 XCP-D packed projections. Yale's 12 packed projections leave the majority unresolved.

## Taran

The archived extraction, target candidate and coordinate records under taran are sufficient for the crossing-count replay.

    python analysis/taran_laterality.py --trace taran/taran_figure2_trace_results.json --evidence taran/taran_extended_evidence.json --coordinates taran/taran-column-provenance.tsv --out taran-replay.json

To regenerate the earlier raster evidence, install Pillow into the audit environment and run the included source replay. Its inputs are the pinned public author archives and published Figure 2. The command verifies their bytes against the original trace records. Its outputs can replace the evidence and coordinate inputs above.

    python -m pip install Pillow
    python taran/taran_extended_evidence.py --prior taran/taran_figure2_trace_results.json --out raster-replay.json --table coordinates-replay.tsv

Compare the result with evidence/taran-laterality.json. These are sensitivity ranges over the tested raster candidates. The original extraction order remains to be verified.

## Independent arithmetic checks

The following post-run check uses counts within exact coefficient bins for Ghent's packed vectors and enumerates the compatible axis orders for its square matrices. For Taran it enumerates the injective target assignments. Run it after the Ghent predictions and the Taran replay.

    python analysis/check_extrema.py --issued issued --roi-table derived/ghent-rois.tsv --ghent-results ghent-replay --taran-input taran --taran-results taran-replay.json

The expected check covers 120 packed and 72 square cases and enumerates 3, 15 and 220 maps across the three Taran windows. See evidence/extrema-cross-check.json.

Every distributed file has a SHA-256 digest in SHA256SUMS.txt. The protocol commit and lock receipts record the code and decision order. The bundle retrieves the underlying numerical data from their public custodians.
