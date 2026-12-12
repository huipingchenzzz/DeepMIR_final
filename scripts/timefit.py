"""Steady time for v7: precise beat period, whole-bar loops, and fitting the hum's speed to the song's beat.
Run directly: checks on MUSDB dev (speed of each simulated hum is known exactly)."""
import json, numpy as np
import snap
START, END = 14., 30.


def comb(B, lo, hi, sd=.03):
    """best evenly spaced grid: (score, period, phase); score = how many beats sit on it"""
    best = (-1, None, None)
    for p in np.arange(lo, hi, .0005):
        z = B % p; a = np.angle(np.exp(2j * np.pi * z / p).mean()) / (2 * np.pi) * p
        for c in (a, float(np.median(z))):
            r = (B - c + p / 2) % p - p / 2; s = np.exp(-(r / sd) ** 2 / 2).mean()
            if s > best[0]: best = (float(s), float(p), float(c))
    return best


def period(B, near=None):
    """robust beat period of one side. -> period, time of a beat, score in 0-1. Missed, doubled or stray beats do not bias it."""
    B = np.asarray(B, float); d = np.diff(B); d = d[(d > .2) & (d < 1.6)]
    if len(d) < 4: return None
    if near: s, p, c = comb(B, near * .985, near * 1.015)
    else:
        h = np.histogram(d, np.arange(.2, 1.62, .04)); m1 = h[1][h[0].argmax()] + .02; s, p, c = max((comb(B, m * .95, m * 1.05) for m in {round(float(np.median(d)), 3), round(float(m1), 3)}), key=lambda z: z[0])
    r = (B - c + p / 2) % p - p / 2; k = np.abs(r) < .06
    if k.sum() >= 4:
        ix = np.round((B[k] - c) / p); q, e = np.polyfit(ix, B[k], 1)
        if abs(q / p - 1) < .01: p, c = float(q), float(e)
    return p, c, s


def grid(beats):
    """even beat grid through the gap that meets the beats on both sides -> times, period"""
    B = np.asarray(beats); a, b = period(B[B < START]), period(B[B >= END])
    if a and b:
        r = b[0] / a[0]
        if r > 1.6: b = (b[0] / 2, b[1], b[2])
        elif r < .62: a = (a[0] / 2, a[1], a[2])
    if a and b and abs(b[0] / a[0] - 1) > .025:                 # sides disagree: trust the clearer one, songs rarely change tempo in 16 s
        if a[2] >= b[2]: b = period(B[B >= END], a[0])
        else: a = period(B[B < START], b[0])
    if not a and not b: return None
    if not a: a = b
    if not b: b = a
    la = a[1] + a[0] * np.floor((START - a[1]) / a[0]); fb = b[1] + b[0] * np.ceil((END - b[1]) / b[0]); m = (a[0] + b[0]) / 2; k = max(1, round((fb - la) / m)); h = round((fb - la) / m - .5) + .5
    if abs((fb - la) / k / m - 1) > .008 and abs((fb - la) / h / m - 1) < .5 * abs((fb - la) / k / m - 1): k = h      # tracker sits on the off-beat on one side
    p = (fb - la) / k; g = la + p * np.arange(int(np.floor(k)) + 1); fb = g[-1] + p if k != int(k) else fb; fb = fb - b[0] if k != int(k) else fb
    grid.sides = (a[0], b[0])
    return np.r_[la - a[0] * np.arange(8, 0, -1), g, fb + b[0] * np.arange(1, 9)], float(p), abs(p / ((a[0] + b[0]) / 2) - 1)


def fit_speed(notes, g, p, sr=.03, wt=1., st=.07, sphase=.2):
    """joint search of hum speed and phase: long, clear notes should start on beats / 8ths. returns song s per hum s, offset s, gain over no change"""
    t = np.array([n[0] for n in notes]); d = np.array([n[1] - n[0] for n in notes]); w = np.sqrt(np.minimum(d / p, 2)); w = w / w.sum() * np.sqrt(len(t))
    R = np.arange(.94, 1.0601, .0025); O = np.arange(-.4, .401, .02); ix = np.arange(len(g)); S = np.zeros((len(R), len(O)))
    for i, r in enumerate(R):
        u = np.interp(START + t[None] * r + O[:, None], g, ix); S[i] = wt * (snap._pull(u, st, (1., .7, .3)) * w).sum(1) - (np.log(r) / sr) ** 2 / 2 - (O / sphase) ** 2 / 2
    i, j = np.unravel_index(S.argmax(), S.shape); return float(R[i]), float(O[j]), float(S.max() - S[len(R) // 2].max())


if __name__ == "__main__":
    from pathlib import Path
    D = Path("/home/md-531-3080/Desktop/DeepMIR_final/data/musdb_eval"); I = [x for x in json.loads((D / "index.json").read_text())["items"] if x["split"] == "dev"]; Z = []
    for x in I:
        c = json.loads((D / "items" / x["id"] / "context.json").read_text()); g = grid(c["beats"])
        if g: Z.append((x, g))
    print(len(Z), "items; grid needs tempo change > 3%:", np.mean([g[2] > .03 for _, g in Z]).round(2)); T = np.array([x["hum_rate"] for x, _ in Z]); drift = lambda r: np.abs(r - T) * 8    # s at mid gap
    print(f"no change          err {np.abs(1-T).mean():.4f}  within 1%: {(np.abs(1-T)<.01).mean():.2f}")
    for sr in (.02, .03, .05):
        for wt in (1., 2., 4.):
            r = np.array([fit_speed(x["hum_notes"], g[0], g[1], sr, wt)[0] for x, g in Z]); print(f"fit sr={sr} wt={wt}  err {np.abs(r-T).mean():.4f}  within 1%: {(np.abs(r-T)<.01).mean():.2f}")
    tr = [(x, g) for x, g in Z]; r = np.array([fit_speed([(a - 14, b - 14, p) for a, b, p in x["ref_notes"]], g[0], g[1])[0] for x, g in tr]); print("original singing (true 1.0): within 1%", (np.abs(r - 1) < .01).mean().round(2))
