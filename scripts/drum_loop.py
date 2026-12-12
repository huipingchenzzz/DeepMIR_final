"""Drum continuation v2: no bar lines needed.
Each side of the gap is extended into it by its own best repeat lag S, found from the drums' self-similarity in
kick / snare / cymbal onset curves (lags near whole multiples of the beat are preferred, so tracker octave or bar errors do
not matter). The two extensions meet near the middle; their remaining offset is removed by a tiny speed change."""
import numpy as np, librosa
from drum_layer import SR, START, END
H = 128; FS = SR / H; GAP = END - START; BANDS = ((20, 150), (150, 2500), (5000, 16000))


def bands(y):
    S = np.abs(librosa.stft(y.mean(1), n_fft=1024, hop_length=H)); f = librosa.fft_frequencies(sr=SR, n_fft=1024); out = []
    for a, b in BANDS:
        e = np.log1p(50 * S[(f >= a) & (f < b)].mean(0)); d = np.maximum(0, np.diff(e, prepend=e[0])); d = np.convolve(d, np.hanning(9) / 4, "same"); out.append(d)
    return np.array(out)                                     # 3 x frames


def sim(A, B):
    """cosine similarity of onset curves after removing the mean, averaged over active bands (weighted by energy)"""
    a, b = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True); n = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)); w = np.sqrt(n)
    return float(((a * b).sum(1) / (n + 1e-9) * w).sum() / (w.sum() + 1e-9))


def lag(E, beat, need, par):
    """best repeat lag in seconds; long lags get a small bonus (fewer audible repeats)"""
    T = E.shape[1] / FS; best = (-9, None, 0)
    for l in range(int(1.0 * FS), int(min(T - par["olap"], need) * FS), 2):
        s = l / FS; r = sim(E[:, l:], E[:, :-l]); k = s / beat; off = abs(k - round(k)); sc = r - par["wb"] * min(off, .5) + par["wl"] * np.log2(s) + (par["w4"] if round(k) % 4 == 0 and off < .06 else 0)
        if sc > best[0]: best = (sc, l, r)
    l0 = best[1]
    if l0 is None: return None, 0.
    l = max(range(max(1, l0 - 3), l0 + 4), key=lambda q: sim(E[:, q:], E[:, :-q])); return l / FS, best[2]


PAR = dict(olap=4.0, wb=.2, wl=.03, w4=.05, snap=.12)


def extend(y, S, n, back=False):
    """continue y for n samples by repeating its last S seconds (or before its start if back)"""
    L = int(round(S * SR)); z = y[::-1] if back else y; f = SR // 100; pre = z[-L - f:]; out = np.zeros((n + f, 2), np.float32); r = np.linspace(0, 1, f)[:, None].astype(np.float32); t = 0
    while t < n:                                               # each copy starts f samples early and is crossfaded
        c = pre.copy(); c[:f] *= r; e = min(n + f, t + L + f); k = e - t; tail = c[:k].copy()
        if k == L + f: tail[-f:] *= r[::-1]
        out[t:e] += tail; t += L
    out = out[f:]; return out[::-1] if back else out                # sample 0 follows directly after y


def continue_drums2(pre, post, beats, par=PAR):
    B = np.array(beats); n = int(GAP * SR); out = np.zeros((int(START * SR) + n + len(post), 2), np.float32); info = {}; db = lambda x: np.diff(x)
    bt = np.r_[db(B[B < START]), db(B[B >= END])]; bt = bt[(bt > .2) & (bt < 1.5)]; X = {}
    for k, y, sel in (("pre", pre, B < START), ("post", post, B >= END)):
        d = db(B[sel]); d = d[(d > .2) & (d < 1.5)]; beat = float(np.median(d)) if len(d) > 4 else float(np.median(bt)) if len(bt) else .5
        E = bands(y); S, r = lag(E, beat, 8.5, par); X[k] = (S, r, beat); info[k] = dict(lag=S, sim=round(r, 2), beat=beat)
    rms = {k: float(np.sqrt((y ** 2).mean())) for k, y in (("pre", pre), ("post", post))}
    if X["pre"][0] is None and X["post"][0] is None: return None, info
    if X["pre"][0] is None or X["post"][0] is None:
        k = "pre" if X["pre"][0] else "post"; g = extend(pre, X[k][0], n) if k == "pre" else extend(post, X[k][0], n, True)
    else:
        a, b = extend(pre, X["pre"][0], n), extend(post, X["post"][0], n, True); Ea, Eb = bands(a), bands(b); m = par["snap"]; i0, i1 = int(4 * FS), int(12 * FS); M = int(m * FS)
        off = max(range(-M, M + 1), key=lambda l: sim(Ea[:, i0:i1], Eb[:, i0 + l:i1 + l]) - .1 * abs(l) / M); c = sim(Ea[:, i0:i1], Eb[:, i0 + off:i1 + off]); d = off / FS; info.update(offset_ms=round(d * 1000), agree=round(c, 2))
        if abs(d) > .004 and c > .2:                             # b is late by d at the middle -> a later by d/2, b earlier by d/2
            t = np.arange(n) / SR; mid = GAP / 2; wa = np.clip(t / mid, 0, 1); wb = np.clip((GAP - t) / mid, 0, 1)
            ip = lambda y, q: np.stack([np.interp(q, t, y[:, j]) for j in (0, 1)], 1).astype(np.float32); a, b = ip(a, t - wa * d / 2), ip(b, t + wb * d / 2)
        e = bands(a + b).sum(0); j0, j1 = int(6.5 * FS), int(9.5 * FS); j = int((j0 + int(e[j0:j1].argmax())) * H) - int(.02 * SR); f = SR // 50   # join just before a strong hit
        w = np.clip((np.arange(n) - j) / f, 0, 1)[:, None]; g = a * (1 - w) + b * w; info["join_s"] = round(j / SR, 2)
    s = int(START * SR); out[s:s + n] = g; info["rms"] = rms; return out, info
