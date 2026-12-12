"""Context-aware snapping of a hummed melody (training-free).

1. decode(): f0 -> notes by Viterbi over {rest, semitones}. The key of the surrounding music enters as a
   cost paid once per note, so glides and slightly-off notes fall onto the scale while a chromatic note that
   is held in tune survives. lam=0 is the key-agnostic baseline with the same segmentation.
2. fit_ratio(): tempo ratio from beats tracked on the hum itself, left at 1 when the evidence is weak;
   fit_phase(): small shift around the start the user marked that puts onsets on the song's beat grid.
3. quantize(): Viterbi assignment of onsets to 16th-note ticks; inter-onset cost lets the hum drift.
The song grid comes from beats outside the gap only (bridge_grid).
Units: pitches in MIDI, hum times in seconds, grid positions in beats.
"""
import numpy as np

FPS = 100
# chosen on dev halves only: decode = large gain on amateur hums without hurting professional singing
P = dict(sigma=.5, switch=8., lam=2., rest=2.5,            # decode
         sr=.05, gate=.5, wb=10., sb=.012,                  # fit_ratio: log-ratio prior, required evidence, comb weight / width
         st=.08, w=(1., .7, .35), ss=.2, wp=3.,             # fit_phase: onset sd (beats), tick weights, start-mark sd (s), weight
         sabs=.15, sioi=.15, lev=(0., .5, 1.5))            # quantize


def track(y16, device="cuda"):
    """16 kHz mono -> (midi pitch, voiced) at 100 fps"""
    import torch, torchcrepe, librosa
    f, p = torchcrepe.predict(torch.tensor(y16, dtype=torch.float32)[None], 16000, hop_length=160, fmin=50, fmax=1000,
                              model="full", return_periodicity=True, batch_size=1024, device=device)
    return librosa.hz_to_midi(f[0].cpu().numpy()), p[0].cpu().numpy()


def tuning(x, v):
    """constant offset from equal temperament, in (-.5, .5]"""
    return float(np.angle(np.exp(2j * np.pi * x[v]).mean()) / (2 * np.pi)) if v.any() else 0.


def decode(x, v, logprof=None, lam=None, par=P):
    """logprof: 12 log-probabilities of pitch classes IN THE HUM'S OWN KEY (song profile rotated by -shift).
    returns [[start_s, end_s, midi_int], ...]"""
    if v.sum() < 10: return []
    lam = par["lam"] if lam is None else lam
    z = np.where(v, x - tuning(x, v), 0.); lo, hi = int(z[v].min()) - 2, int(z[v].max()) + 3
    S = np.arange(lo, hi + 1); n = len(S)
    em = np.minimum((z[:, None] - S[None]) ** 2 / (2 * par["sigma"] ** 2), 6.); em[~v] = par["rest"]
    rest = np.where(v, par["rest"], 0.)
    enter = np.full(n, par["switch"] / 2) if logprof is None else par["switch"] / 2 + lam * (logprof.max() - logprof[S % 12])
    leave = par["switch"] / 2; T = len(x); D = np.zeros(n); R = 0.; bn = np.zeros((T, n), int); br = np.zeros(T, int)
    for t in range(T):                                       # state n (last index) = rest
        j = int(D.argmin()); m = D[j] + leave                # cheapest note to leave
        src = min(m, R); s = j if m < R else n
        stay = D; go = src + enter; tk = go < stay
        bn[t] = np.where(tk, s, np.arange(n)); Dn = np.where(tk, go, stay) + em[t]
        br[t] = j if m < R else n; R = min(R, m) + rest[t]; D = Dn
    q = int(D.argmin()) if D.min() < R else n; path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = q; q = bn[t, q] if q < n else br[t]
    e = np.flatnonzero(np.diff(path)) + 1
    return [[a / FPS, b / FPS, int(S[path[a]])] for a, b in zip(np.r_[0, e], np.r_[e, T]) if path[a] < n]


def pc_profile(key_posterior, pr):
    """song-key posterior [(logp, (tonic, mode))] and learned profiles -> log pitch-class profile of the song"""
    q = sum(np.exp(l) * np.roll(np.exp(pr[m]), t) for l, (t, m) in key_posterior); return np.log(q / q.sum())


def bridge_grid(beats, start, end):
    """beat times through the gap from beats outside it; returns (period, grid times) with the grid meeting both seams"""
    B = np.asarray(beats); a, b = B[B < start], B[B >= end]
    ia, ib = np.diff(a), np.diff(b)
    if len(ia) < 3 and len(ib) < 3: return None
    per = float(np.median(np.r_[ia[-16:], ib[:16]]))
    if len(a) and len(b) and len(ia) >= 3 and len(ib) >= 3:
        k = max(1, round((b[0] - a[-1]) / per)); g = np.linspace(a[-1], b[0], k + 1)
        return float((b[0] - a[-1]) / k), np.r_[a, g[1:-1], b]
    if len(ia) >= 3: return per, np.r_[a, a[-1] + per * np.arange(1, int((end + 4 - a[-1]) / per))]
    return per, np.r_[b[0] - per * np.arange(int((b[0] - start + 4) / per), 0, -1), b]


def _pull(u, st, w):
    """how well onsets at beat positions u sit on beats / 8ths / 16ths"""
    f = u % 1; d = lambda c: np.minimum(np.abs(f - c), 1 - np.abs(f - c)); g = lambda c: np.exp(-d(c) ** 2 / (2 * st ** 2))
    return np.max(np.stack([w[0] * g(0.), w[1] * g(.5), w[2] * g(.25), w[2] * g(.75)]), 0)


def fit_ratio(hum_beats, period, par=P):
    """song speed / hum speed; beats of the hum must be equally spaced at 1/2, 1 or 2 song beats after scaling"""
    R = np.exp(np.linspace(-.08, .08, 161)); q = np.zeros(161); h = np.asarray(hum_beats, float)
    if len(h) < 6: return 1.
    for m in (.5, 1, 2):
        io = np.concatenate([(h[k:] - h[:-k]) / k for k in (1, 2, 4)]); z = R[:, None] * io[None] / period * m      # hum s -> song s
        q = np.maximum(q, np.exp(-((z - 1) / par["sb"]) ** 2 / 2).mean(1))
    s = par["wb"] * q - (np.log(R) / par["sr"]) ** 2 / 2; j = int(s.argmax()); return float(R[j]) if s[j] - s[80] >= par["gate"] else 1.


def fit_phase(notes, ratio, period, u0, par=P):
    """beat offset to add so onsets pull onto ticks; u0 = beat position of the user's start mark (hum time 0)"""
    t = np.array([n[0] for n in notes]); d = np.array([n[1] - n[0] for n in notes]); w = np.sqrt(np.minimum(d / period, 2)); w = w / w.sum()
    D = np.arange(-.5, .501, .02); s = (_pull(u0 + t[None] * ratio / period + D[:, None], par["st"], par["w"]) * w).sum(1) * par["wp"] - (D * period / par["ss"]) ** 2 / 2
    return float(u0 + D[int(s.argmax())])


def quantize(u, par=P, div=4):
    """onsets u (beats, increasing) -> tick positions (beats)"""
    u = np.asarray(u, float); K = np.arange(-2, 3) if div <= 2 else np.arange(-3, 4); c = np.round(u * div).astype(int); n = len(u)
    tick = c[:, None] + K; lev = np.where(tick % div == 0, par["lev"][0], np.where(tick % (div // 2) == 0, par["lev"][1], par["lev"][2]))
    E = ((u[:, None] - tick / div) / par["sabs"]) ** 2 / 2 + lev; V = E[0]; bp = []
    for i in range(1, n):
        dg = (tick[i][None] - tick[i - 1][:, None]); C = ((u[i] - u[i - 1] - dg / div) / par["sioi"]) ** 2 / 2 + np.where(dg <= 0, 1e6, 0)
        M = V[:, None] + C; bp.append(M.argmin(0)); V = M.min(0) + E[i]
    q = [int(V.argmin())]
    for b in reversed(bp): q.append(int(b[q[-1]]))
    return tick[np.arange(n), q[::-1]] / div


def snap_time(notes, hum_beats, grid, period, start, par=P, local=True):
    """hum-second notes -> song-second notes. start = song time of hum time 0 as marked by the user (approximate)."""
    ix = np.arange(len(grid)); r = fit_ratio(hum_beats, period, par); h = fit_phase(notes, r, period, float(np.interp(start, grid, ix)), par)
    on = np.array([n[0] for n in notes]) * r / period + h; off = np.array([n[1] for n in notes]) * r / period + h; q = quantize(on, par) if local else on; out = []
    for i, n in enumerate(notes):
        e = q[i] + (off[i] - on[i])
        if i + 1 < len(notes): e = q[i + 1] if on[i + 1] - off[i] < .12 else min(e, q[i + 1])          # keep legato, keep rests
        out.append([float(np.interp(q[i], ix, grid)), float(np.interp(max(e, q[i] + .1), ix, grid)), n[2]])
    return out, dict(ratio=r, shift=h)


if __name__ == "__main__":                                   # synthetic self-test
    rng = np.random.default_rng(0); prof = np.log(np.where(np.isin(np.arange(12), [0, 2, 4, 5, 7, 9, 11]), .13, .018)); ep = []; et = []; ch = []
    for _ in range(40):
        per = rng.uniform(.4, .8); r = rng.uniform(.95, 1.05); n = 20; ioi = np.repeat(rng.choice([.5, 1, 2], n // 2), 2); p = 60 + rng.choice([0, 2, 4, 5, 7, 9, 11], n); c = int(rng.integers(3, n - 3)); p[c] = 66
        on = np.r_[0, np.cumsum(ioi)[:-1]]; t0 = np.sort((on + rng.normal(0, .03, n)) * per / r); t0 -= min(t0[0], 0); t1 = np.r_[t0[1:], t0[-1] + per] - .03; T = int((t1[-1] + .3) * FPS); x = np.zeros(T); v = np.zeros(T, bool)
        for a, b, q in zip(t0, t1, p + rng.normal(0, .18, n)): a, b = int(a * FPS), int(b * FPS); x[a:b] = q + .15 * np.sin(np.arange(b - a) / 3) + .27; v[a:b] = 1; x[a:a + 4] -= np.linspace(1.5, 0, 4)[:len(x[a:a + 4])]
        f = lambda N: np.mean([next((q[2] for q in N if q[0] <= m < q[1]), -1) == k for m, k in zip((t0 + t1) / 2, p)]); N = decode(x, v, prof); ep.append((f(decode(x, v)), f(N))); m = (t0[c] + t1[c]) / 2; ch.append(next((q[2] for q in N if q[0] <= m < q[1]), -1) == 66)
        grid = np.arange(0, 60) * per; hb = np.arange(0, t1[-1], per / r) + rng.normal(0, .01, len(np.arange(0, t1[-1], per / r)))
        Q, i = snap_time([[a, b, int(q)] for a, b, q in zip(t0, t1, p)], hb, grid, per, 8 * per + rng.uniform(-.15, .15)); et.append((abs(i["ratio"] / r - 1), np.mean(np.abs(np.array([q[0] for q in Q]) / per - 8 - on) < .01)))
    print("pitch acc no-key/key", np.round(np.mean(ep, 0), 3), "held chromatic kept", np.mean(ch), "| ratio err, onsets on the right tick", np.round(np.mean(et, 0), 3))
    B = np.arange(0, 48, .5); g = bridge_grid(np.r_[B[B < 14], B[B >= 30]], 14, 30); print("grid", g[0], np.abs(g[1] - B).max())
