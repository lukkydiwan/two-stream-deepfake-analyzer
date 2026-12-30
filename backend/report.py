"""Write the number tables in README.md and ERROR_ANALYSIS.md from results/.

    python report.py           # rewrite the generated blocks
    python report.py --check   # exit 1 if a document does not match the results files
"""
import json
import re
import sys

import pandas as pd

from data import ROOT, SPLITS_CSV
from model import MODES

RES, REPO = ROOT / "results", ROOT.parent
R = json.loads((RES / "results.json").read_text())


def pct_ci(value, ci):
    return f"{value:.1%} ({ci[0]:.1%} to {ci[1]:.1%})"


def results_table():
    rows = ["| Mode | Video AUC (95% CI) | Accuracy (95% CI) | Balanced acc. | Precision | Recall | F1 | Real called fake | Fakes missed | Frame AUC |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODES:
        r = R["modes"][m]
        v, ci, c = r["video"], r["video_ci95"], r["confusion"]
        rows.append(f"| `{m}` | {v['auc']:.3f} ({ci['auc'][0]:.3f} to {ci['auc'][1]:.3f}) | {pct_ci(v['accuracy'], ci['accuracy'])} "
                    f"| {v['balanced_accuracy']:.1%} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} "
                    f"| {c['fp']} of {R['n_real']} | {c['fn']} of {R['n_fake']} | {r['frame_auc']:.3f} |")
    d = R["auc_difference"]["both_minus_rgb"]
    rows += ["", f"Test set: {R['n_videos']} videos ({R['n_real']} real, {R['n_fake']} fake), {R['n_frames']} frames. "
             f"Intervals: {R['bootstrap_resamples']} bootstrap resamples over videos.", "",
             f"AUC of `both` minus `rgb`: {d['value']:+.4f} (95% CI {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f})."]
    return "\n".join(rows)


def split_table():
    s = pd.read_csv(SPLITS_CSV)
    n = s.groupby(["split", "label"]).size()
    people = {"train": "all others", "val": "id49 to id58", "test": "id39 to id48"}
    return "\n".join(["| Split | People | Real videos | Fake videos |", "|---|---|---|---|"] +
                     [f"| {k} | {p} | {n[k, 0]} | {n[k, 1]} |" for k, p in people.items()])


def checks_table():
    people, sw = (json.loads((RES / f"check_{n}.json").read_text()) for n in ("people", "swap"))
    rows = ["| Check | Result |", "|---|---|",
            f"| Same person under two IDs? | {people['ids_compared']} IDs compared by face embedding. Closest pair of different IDs: "
            f"{people['different_id_similarity']['max']:.2f}. Same person: median {people['same_id_similarity']['median']:.2f}, "
            f"5th percentile {people['same_id_similarity']['p5']:.2f}. No suspect pair. |"]
    for m in MODES:
        x = sw["modes"][m]
        q = x["mean_fake_probability"]
        rows.append(f"| `{m}`: face or scene? | Fake face in the real scene scores {q['real_scene_fake_face']:.2f}; real face in the fake "
                    f"scene scores {q['fake_scene_real_face']:.2f}. The score follows the face in {x['score_follows_face']} of {sw['pairs_used']} pairs. |")
    return "\n".join(rows)


def error_table():
    v = {m: pd.read_csv(RES / f"test_eval_videos_{m}.csv").set_index("video") for m in MODES}
    thr = {m: R["modes"][m]["threshold"] for m in MODES}
    d = pd.DataFrame({m: v[m].prob_fake for m in MODES})
    label = v["rgb"].label
    wrong = pd.DataFrame({m: (d[m] >= thr[m]).astype(int) != label for m in MODES})
    frames = pd.read_csv(RES / "test_eval_frames_both.csv").groupby("video").prob_fake
    out = []
    for lab, title in ((0, "False positives: real videos called fake"), (1, "False negatives: fakes that were missed")):
        sel = d[wrong.any(axis=1) & (label == lab)]
        sel = sel.sort_values("both", ascending=bool(lab))
        out += [f"### {title}", "", "Bold = wrong. The last column is the lowest and highest single-frame score from `both`.", "",
                "| Video | " + " | ".join(f"`{m}` (threshold {thr[m]:.2f})" for m in MODES) + " | `both` frame range |", "|---|---|---|---|---|"]
        for vid, row in sel.iterrows():
            cells = [f"**{row[m]:.3f}**" if wrong.loc[vid, m] else f"{row[m]:.3f}" for m in MODES]
            f = frames.get_group(vid)
            out.append(f"| `{vid}` | {' | '.join(cells)} | {f.min():.2f} to {f.max():.2f} |")
        out.append("")
    real39 = [x for x in d.index if re.fullmatch(r"id39_\d+", x)]
    fake46 = [x for x in d.index if re.fullmatch(r"id46_id\d+_\d+", x)]
    out += ["### Where the errors cluster", "",
            "| Mode | False positives from person id39 | Missed fakes built on id46 clips |", "|---|---|---|"]
    for m in MODES:
        c = R["modes"][m]["confusion"]
        out.append(f"| `{m}` | {int(wrong.loc[real39, m].sum())} of {c['fp']} (id39 has {len(real39)} real test videos) "
                   f"| {int(wrong.loc[fake46, m].sum())} of {c['fn']} (there are {len(fake46)} such fakes) |")
    return "\n".join(out)


BLOCKS = {"results": results_table, "splits": split_table, "checks": checks_table, "errors": error_table}


def render(text, expected):
    for name in expected:
        if f"<!-- {name}:start -->\n" not in text or f"<!-- {name}:end -->" not in text:
            raise SystemExit(f"Missing '{name}' markers")
    for name, fn in BLOCKS.items():
        text = re.sub(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)",
                      lambda m, fn=fn: m[1] + fn().rstrip() + "\n" + m[2], text, flags=re.S)
    return text


if __name__ == "__main__":
    stale = []
    for name, expected in (("Readme.md", ("results", "splits", "checks")), ("ERROR_ANALYSIS.md", ("errors",))):
        path = REPO / name
        old = path.read_text(encoding="utf-8")
        new = render(old, expected)
        if new != old:
            stale.append(name)
            if "--check" not in sys.argv:
                path.write_text(new, encoding="utf-8", newline="\n")
    print("changed:" if stale else "up to date", *stale)
    if stale and "--check" in sys.argv:
        raise SystemExit(1)
