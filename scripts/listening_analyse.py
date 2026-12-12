"""Analysis of the blind listening test. PLAN FIXED 2026-12-13, before any answer was collected:
 exclude a listener if `other_song` is rated >= `original` on `fit` in more than half of the 6 songs; practice page never counts.
 main question  : fit, original minus copy_bars. Context measures put the copy above the original; listeners refute that ranking if original > copy
                  (95% CI above 0). CI crossing 0 = undecided, NOT "equal".
 second         : fit, copy_bars minus model_fill (is the copy the stronger baseline?). Third: the same two for `like`.
 exploratory    : does the context measure follow the ratings, song by song?
CI: listeners and songs resampled together, 10000 times.   python listening_analyse.py [results folder] | power"""
import sys, json, numpy as np
from pathlib import Path
O = Path("/home/md-531-3080/Desktop/DeepMIR_final/outputs/listening"); C = ["original", "copy_bars", "model_fill", "other_song"]; PAIRS = [("original", "copy_bars"), ("copy_bars", "model_fill"), ("original", "model_fill")]


def boot(D, n=10000, seed=0):
    """D: listeners x songs of differences with nan. -> mean, 95% CI"""
    r = np.random.default_rng(seed); a, b = D.shape; o = np.empty(n)
    for k in range(n): z = D[np.ix_(r.integers(0, a, a), r.integers(0, b, b))]; o[k] = np.nanmean(z) if np.isfinite(z).any() else np.nan
    return float(np.nanmean(D)), *np.nanpercentile(o, [2.5, 97.5])


def table(res, key):
    T = {q: np.full((len(res), 12, 4), np.nan) for q in ("fit", "like")}
    for j, r in enumerate(res):
        for h, v in r["r"].items():
            k = key[h]
            if not k["practice"]:
                for q in T: T[q][j, k["song"], C.index(k["cond"])] = v.get(q, np.nan)
    return T


def power():
    for nl in (6, 8, 10, 12, 16):
        for eff in (.5, .8):
            r = np.random.default_rng(1); hit = 0
            for s in range(200):
                D = eff + r.normal(0, .4, (nl, 1)) + r.normal(0, .6, (1, 12)) + r.normal(0, .9 * 2 ** .5, (nl, 12))
                for l in range(0, nl, 2): p = r.permutation(12); D[l, p[6:]] = np.nan; D[l + 1, p[:6]] = np.nan if l + 1 < nl else 0
                hit += boot(D, 400, s)[1] > 0
            print(f"{nl:2d} listeners, true difference {eff}: found in {hit/2:.0f}% of simulated tests", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["power"]: power(); sys.exit()
    key = json.loads((O / "key.json").read_text()); fs = sorted(Path(sys.argv[1] if len(sys.argv) > 1 else O / "results").glob("*.json")); res = [json.loads(f.read_text()) for f in fs]
    if not res: print("no results yet"); sys.exit()
    ns = [r["n"] for r in res]; assert len(set(ns)) == len(ns), f"same listener number twice: {ns}"; T = table(res, key); bad = np.array([np.nanmean(np.where(np.isnan(t[:, 0] - t[:, 3]), np.nan, t[:, 3] >= t[:, 0])) > .5 for t in T["fit"]])
    print(len(res), "listeners; excluded by the attention check:", [n for n, b in zip(ns, bad) if b]); T = {q: t[~bad] for q, t in T.items()}
    for q in T:
        print(f"\n{q}: mean " + "  ".join(f"{c} {np.nanmean(T[q][..., i]):.2f}" for i, c in enumerate(C)))
        for x, y in PAIRS: m, l, h = boot(T[q][..., C.index(x)] - T[q][..., C.index(y)]); print(f"   {x} - {y}: {m:+.2f}  95% CI [{l:+.2f}, {h:+.2f}]", "clear" if l * h > 0 else "undecided")
    R = {(r["id"], r["cand"]): r for r in json.loads((O.parent / "context_study/rows.json").read_text())}; it = {k["song"]: k["item"] for k in key.values()}
    print("\nper song: rating(original-copy) vs context measure(original-copy); measure agrees with listeners on the sign")
    d = np.nanmean(T["fit"][..., 0] - T["fit"][..., 1], 0)
    for m, n in (("clap", "MERT"), ("chroma", "harmony"), ("spec", "timbre")): e = np.array([R[it[s], "original"][m] - R[it[s], "copy_bars"][m] for s in range(12)]); ok = np.isfinite(d) & (d != 0); print(f"   {n}: copy scored above original in {int((e < 0).sum())}/12 songs; same sign as listeners {int((np.sign(e) == np.sign(d))[ok].sum())}/{int(ok.sum())}")
