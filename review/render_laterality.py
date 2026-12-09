"""Write manuscript values and table rows from the saved crossing reports."""

import argparse
import json
from pathlib import Path


def table(path, rows):
    path.write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
                    + "\\bottomrule\n", encoding="utf-8")


def judgements(summary):
    return "/".join(str(summary[key]) for key in ("correct", "wrong", "unresolved"))


def interval(values):
    return str(values[0]) if values[0] == values[1] else f"{values[0]}--{values[1]}"


def render(results, out):
    ghent = json.loads((results / "ghent" / "ghent-laterality-summary.json").read_bytes())
    native = json.loads((results / "native-laterality.json").read_bytes())["summary"]
    taran = json.loads((results / "taran-laterality.json").read_bytes())
    exact = ghent["All 72 exact ambiguities"]
    rounded = ghent["All rounded cases"]
    taran_main = taran["ranges_by_target_window"]["0.010"]
    macros = {
        "LatExactNumber": exact["cases"], "LatExactCorrect": exact["crossing_bounds"]["correct"],
        "LatExactForcedWrongCount": exact["cases"] - exact["forced_map"]["exact_count"],
        "LatExactWidth": interval(exact["crossing_bounds"]["width_range"]),
        "LatExactPositiveWidth": exact["crossing_bounds"]["gains_with_nonzero_width"],
        "LatExactSingleton": exact["crossing_bounds"]["exact_count"],
        "LatRoundedCorrect": rounded["crossing_bounds"]["correct"],
        "LatRoundedCurrent": rounded["current_lexis"]["correct"], "LatRoundedGain": rounded["crossing_bounds"]["gains_vs_current"],
        "LatTotal": ghent["All cases"]["cases"], "LatCovered": ghent["All cases"]["crossing_bounds"]["covered"],
        "LatYaleWidth": interval(native["ds007286:packed"]["width_range"]),
        "LatTaranReleased": interval(taran_main["released"]["bounds"]),
        "LatTaranInferred": interval(taran_main["source_shift"]["bounds"]),
        "LatTaranDecrease": interval([-v for v in taran_main["change"]["bounds"][::-1]]),
        "LatTaranTargetOnly": taran["nominal_layouts"]["target_only_shift"]["count"],
    }
    (out / "laterality-values.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in macros.items()), encoding="utf-8")
    order = ("Exact twins, square", "Exact twins, packed", "Packed, 5 decimals", "Packed, 6 decimals",
             "Packed, 7 decimals", "Unique controls, square", "Unique controls, packed")
    rows = []
    for key in order:
        s = ghent[key]
        b = s["crossing_bounds"]
        rows.append([key, s["cases"], judgements(s["forced_map"]), judgements(s["current_lexis"]), judgements(b),
                     b["exact_count"], interval(b["width_range"])])
    table(out / "laterality-ghent-rows.tex", rows)

    rows = []
    for dataset, name in (("ds006623", "XCP-D 4S156"), ("ds007286", "Yale Shen268")):
        for form in ("square", "packed"):
            s = native[f"{dataset}:{form}"]
            rows.append([name, form, f"{s['cover']}/{s['runs']}", f"{s['exact']}/{s['runs']}", judgements(s),
                         interval(s["width_range"])])
    table(out / "laterality-native-rows.tex", rows)

    rows = []
    for name, row in taran["ranges_by_target_window"].items():
        old, new, delta = [row[key]["bounds"] for key in ("released", "source_shift", "change")]
        negative = [-value for value in delta[::-1]]
        rows.append([name, interval(old), interval(new), interval(negative)])
    table(out / "laterality-taran-rows.tex", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    render(args.results, args.out)
