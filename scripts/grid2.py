"""Beat grid through the gap that follows gradual tempo change. Anchors on the beats next to the gap, not on a whole-side fit.
Run directly: error against beats tracked on the uncut backing, MUSDB dev."""
import json, numpy as np, timefit as TF
START, END = 14., 30.


def clean(B, near, right):
    """real beats of one side on a chain starting next to the gap: drops stray beats, fills missed ones -> index (0 = nearest gap), time"""
    B = np.asarray(B, float); p, c, s = near
    r = (B - c + p / 2) % p - p / 2; best = None
    Z = B if right else -B[::-1]; Z = Z - (END if right else -START)                      # distance from the gap edge, increasing
    for s0 in range(min(4, len(Z))):                                                       # chain of beats about one period apart
        ix, t = [0], [Z[s0]]
        for z in Z[s0 + 1:]:
            q = (z - t[-1]) / p; k = round(q)
            if k >= 1 and abs(q - k) < .18: ix.append(ix[-1] + k); t.append(z)
        sc = len(ix) - s0 * .5
        if best is None or sc > best[0]: best = (sc, np.array(ix), np.array(t))
    return best[1], best[2]


def side(B, near, right, tau=8.):
    """time of the beat nearest the gap (distance from edge) and the period there; nearby beats count more"""
    ix, t = clean(B, near, right)
    if len(ix) < 4: return None
    w = np.exp(-ix / tau); P = np.polyfit(ix, t, 1, w=np.sqrt(w)); res = t - np.polyval(P, ix); m = np.abs(res) < .07
    if m.sum() >= 4: P = np.polyfit(ix[m], t[m], 1, w=np.sqrt(w[m])); res = t[m] - np.polyval(P, ix[m])
    if abs(P[0] / near[0] - 1) > .04: P = np.array([near[0], np.median(t - ix * near[0])])
    d0 = P[1]; k = np.ceil(-d0 / P[0] - 1e-6); return float(d0 + k * P[0]), float(P[0]), float(np.sqrt(np.mean(res ** 2)))


def grid(beats, tau=8., half=True):
    B = np.asarray(beats, float); L, R = B[B < START], B[B >= END]; a, b = TF.period(L), TF.period(R)
    if a and b:
        r = b[0] / a[0]
        if r > 1.6: b = (b[0] / 2, b[1], b[2])
        elif r < .62: a = (a[0] / 2, a[1], a[2])
        if abs(b[0] / a[0] - 1) > .04:
            if a[2] >= b[2]: b = TF.period(R, a[0])
            else: a = TF.period(L, b[0])
    sa = side(L, a, False, tau) if a else None; sb = side(R, b, True, tau) if b else None
    if not sa and not sb: return None
    if sa and sb:
        x0, pa, _ = sa; x1, pb, _ = sb; t0, t1 = START - x0, END + x1; m = (pa + pb) / 2; n = (t1 - t0) / m
        k = max(1, round(n)); c = [(abs(k * m / (t1 - t0) - 1), k, t1)]
        if half:                                                                           # one side may be tracked on the off-beat
            h = int(np.floor(n)); c += [(abs((h + .5) * m / (t1 - t0) - 1) * 1. + half * .006, h, t1 - pb / 2)]
        _, k, t1 = min(c); u = np.linspace(0, 1, k + 1); T = t1 - t0; q = T / k            # cubic with end slopes pa, pb, limited
        da, db = np.clip([pa / q, pb / q], .97, 1.03); g = t0 + T * ((u ** 3 - 2 * u ** 2 + u) * da + (3 * u ** 2 - 2 * u ** 3) + (u ** 3 - u ** 2) * db)
    elif sa: x0, pa, _ = sa; pb = pa; t0 = START - x0; g = t0 + pa * np.arange(int((END - t0) / pa) + 1); t1 = g[-1]
    else: x1, pb, _ = sb; pa = pb; t1 = END + x1; g = t1 - pb * np.arange(int((t1 - START) / pb) + 1)[::-1]; t0 = g[0]
    grid.sides = (pa, pb); p = (g[-1] - g[0]) / (len(g) - 1); return np.r_[g[0] - pa * np.arange(8, 0, -1), g, g[-1] + pb * np.arange(1, 9)], float(p), abs(p / m - 1) if sa and sb else 0.


def err(g, O):
    """|grid - true beat| at every true beat in the gap; half-beat offsets count as right beats of the other octave only if steady"""
    h = np.interp(np.arange(0, len(g) - .5, .5), np.arange(len(g)), g); e = lambda G, X: np.array([np.abs(G - x).min() for x in X]); O = O[(O >= START) & (O < END)]; H = g[(g >= START) & (g < END)]
    return e(h, O) if len(O) > 1.4 * len(H) else e(g, O), O


if __name__ == "__main__":
    from pathlib import Path
    import soundfile as sf
    D = Path("/home/md-531-3080/Desktop/DeepMIR_final/data/musdb_eval"); I = [x for x in json.loads((D / "index.json").read_text())["items"] if x["split"] == "dev"]; F = D.parent.parent / "outputs/true_beats_dev.json"; TB = json.loads(F.read_text()) if F.exists() else {}
    if len(TB) < len(I):
        from beat_this.inference import Audio2Beats
        M = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)
        for x in I:
            if x["id"] not in TB: y, sr = sf.read(D / "items" / x["id"] / "backing.flac", dtype="float32"); TB[x["id"]] = M(y, sr)[0].tolist()
        F.write_text(json.dumps(TB))
    S = []
    for x in I:                                                                            # only songs whose true beats in the gap are themselves regular
        O = np.array(TB[x["id"]]); o = O[(O > 13) & (O < 31)]; d = np.diff(o)
        if len(d) > 8 and (np.abs(d / np.median(d) - 1) < .1).mean() > .9: S.append((x, O, json.loads((D / "items" / x["id"] / "context.json").read_text())["beats"]))
    print(len(I), "items,", len(S), "with clear beats in the gap")
    def rep(n, f):
        E = []
        for x, O, B in S:
            g = f(B)
            if g is None: E.append([np.nan] * 6); continue
            e, o = err(g[0], O); E.append([np.median(e[(o >= s) & (o < s + 4)]) if ((o >= s) & (o < s + 4)).any() else np.nan for s in (14, 18, 22, 26)] + [np.median(e), np.quantile(e, .9)])
        E = np.array(E); print(f"{n:22s} mean error by quarter " + " ".join(f"{v:.3f}" for v in np.nanmean(E[:, :4], 0)) + f" | songs with 90% of beats within 50 ms {np.nanmean(E[:, 5] < .05):.3f} | songs badly off (median > 80 ms) {np.nanmean(E[:, 4] > .08):.3f}"); return E
    e0 = rep("v7 grid", TF.grid)
    for t in (4., 8., 16.):
        for h in (0, 1, 3): e = rep(f"new tau={t} half={h}", lambda B: grid(B, t, h))
    print("worst now:", [(S[j][0]["id"], round(float(e[j, 5]), 2)) for j in np.argsort(-np.nan_to_num(e[:, 5]))[:8]])
