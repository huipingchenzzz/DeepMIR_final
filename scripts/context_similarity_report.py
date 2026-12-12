"""Reads outputs/context_study/rows.json. Q1 does the original win on context similarity? Q2 does similarity predict agreement with the original?
Q3 does a context-calibrated score (fill should be as varied and as close as the context is to itself) fix it?"""
import json, numpy as np, scipy.stats as st
from pathlib import Path
R = json.loads((Path("/home/md-531-3080/Desktop/DeepMIR_final/outputs/context_study") / "rows.json").read_text()); by = {}
for r in R: by.setdefault(r["id"], {})[r["cand"]] = r
for r in R:
    r["mmd"] = -(r["gg"] + r["cc"] - 2 * r["clap"])                                        # set distance: also needs the right amount of variety
    r["cal"] = -abs(r["clap"] - r["far"]) - abs(r["gg"] - r["cc"])                         # as close as before-part is to after-part, as varied as the context
M = ["spec", "chroma", "clap", "near", "mmd", "cal"]; N = ["original", "copy_bars", "stuck_beat", "noise", "other_song", "model_fill"]; ids = list(by); print(len(ids), "songs")
print("mean       " + "".join(f"{m:>9s}" for m in M + ["gg", "cc", "far", "right_ch", "right_on"]))
for c in N: r = [by[i][c] for i in ids if c in by[i]]; print(f"{c:11s}" + "".join(f"{np.mean([x[m] for x in r]):9.3f}" for m in M + ["gg", "cc", "far", "right_ch", "right_on"]), len(r))
print("\nQ1 share of songs where the fake scores HIGHER than the true original (sign test p)")
for c in N[1:]:
    o = []
    for m in M: d = np.array([by[i][c][m] - by[i]["original"][m] for i in ids if c in by[i]]); k = int((d > 0).sum()); o.append(f"{m} {k/len(d):.2f} (p={st.binomtest(k, len(d)).pvalue:.1g})")
    print(f"{c:11s}", " | ".join(o))
print("\nQ1b share of songs where the original is ranked first among original/copy/stuck/noise/other (chance 0.20)")
for m in M: print(m, round(float(np.mean([max(N[:5], key=lambda c: by[i][c][m]) == "original" for i in ids])), 2), end="  ")
print("\n\nQ2 does similarity predict being right? within-song rank correlation over the fakes; agreement on pairs copy/stuck/noise/other")
for m in M:
    for t in ("right_ch", "right_on"): z = [st.spearmanr([by[i][c][m] for c in N[1:5]], [by[i][c][t] for c in N[1:5]])[0] for i in ids]; print(f"{m:7s}{t:9s} {np.nanmean(z):+.2f}", end="   ")
    z = []                                                                                  # across songs, for copies: does a copy closer to the context agree more with the original?
    print("across songs, copies only:", " ".join(f"{t} {st.spearmanr([by[i]['copy_bars'][m] for i in ids], [by[i]['copy_bars'][t] for i in ids])[0]:+.2f}" for t in ("right_ch", "right_on")))
print("\nQ3 how often does the real gap itself differ from its surroundings more than before differs from after?", round(float(np.mean([by[i]["original"]["clap"] < by[i]["original"]["far"] for i in ids])), 2))
