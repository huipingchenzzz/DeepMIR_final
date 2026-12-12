"""Hum -> notes that keep the tune recognisable: pitch path from snap.decode, plus re-attacks on the same pitch (syllables) found from
loudness / voicing dips. Run directly: 200 real HumTrans hums (song-wise halves), repeats counted as separate notes."""
import sys, json, numpy as np, soundfile as sf, librosa
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
import snap
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks
BEST = dict(depth=4., pdip=.12, flux=.35, gap=.10)


def feats(y16, per):
    """100 fps: loudness dB, voicing, spectral-change strength"""
    n = len(per); e = librosa.feature.rms(y=y16, frame_length=400, hop_length=160)[0][:n]; e = np.pad(e, (0, n - len(e)), mode="edge"); e = 20 * np.log10(e + 1e-5)
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=y16, sr=16000, n_fft=512, hop_length=160, n_mels=40, fmin=80), top_db=60)[:, :n]; M = np.pad(M, ((0, 0), (0, n - M.shape[1])), mode="edge")
    d = np.maximum(M[:, 3:] - M[:, :-3], 0).mean(0); d = np.r_[0, d, 0, 0][:n]; return gf(e, 1.2), gf(np.asarray(per, float), 1.), gf(d, 1.) / (np.percentile(d, 98) + 1e-9)


def reattacks(F, q, e, par=BEST):
    """frames inside note [q, e) where the same pitch is sung again"""
    E, P, D = F; g = int(par["gap"] * 100); out = []
    if e - q < 2 * g: return out
    for t in range(q + g, e - g + 1):
        w = 12; l, r = E[max(q, t - w):t].max(), E[t:min(e, t + w)].max(); dip = min(l, r) - E[t]; pd = min(P[max(q, t - w):t].max(), P[t:min(e, t + w)].max()) - P[t]; fx = D[t:min(e, t + 7)].max()
        out.append(dip / par["depth"] + pd / par["pdip"] + fx / par["flux"])
    s = np.array(out); pk, _ = find_peaks(np.pad(s, 1), height=par.get("th", 2.), distance=g); return [int(q + g + k - 1) for k in pk if 0 <= k - 1 < len(s)]


def notes(y16, x, p, prof, lam=None, par=BEST, N=None):
    N = snap.decode(x, p > .5, prof, lam) if N is None else N; F = feats(y16, p); out = []
    for s, e, n in N:
        c = [int(s * 100)] + reattacks(F, int(s * 100), int(e * 100), par) + [int(e * 100)]
        out += [[u / 100, w / 100, n] for u, w in zip(c[:-1], c[1:])]
    return out


if __name__ == "__main__":
    import snap_eval_humtrans as S
    C = S.f0s(); K = list(C); RK = S.refkeys(K); Z = np.load(S.C / "humtrans_f0.npz"); D = []
    song = lambda k: k.split("_")[1] if "_" in k else k; names = sorted({song(k) for k in K}); dev = set(names[::2])
    for k in K:
        y = librosa.load(S.H / f"wav/{k}.wav", sr=16000)[0]; x, p = Z[k][0].astype(float), Z[k][1].astype(float); t, m = RK[k]; L, _ = S.label(k); D.append((song(k) in dev, y, x, p, np.roll(S.PR[int(m)], int(t)), [n[2] % 12 for n in L], L))
    print(len(D), "hums", len(names), "songs", "| share of label notes that repeat the previous pitch", round(float(np.mean([np.mean(np.diff([n[2] for n in d[6]]) == 0) for d in D])), 2))
    def score(N, d):
        q = [n[2] % 12 for n in N if n[1] - n[0] > .05]; c, _ = S.align(q, d[5]); rep = np.sum(np.diff(q) == 0) / max(1, np.sum(np.diff(d[5]) == 0)); return 1 - c / len(d[5]), len(q) / len(d[5]), rep
    def run(D_, f): return np.mean([score(f(d), d)[:2] for d in D_], 0)
    dv, te = [d for d in D if d[0]], [d for d in D if not d[0]]; base = lambda lam: (lambda d: snap.decode(d[2], d[3] > .5, d[4], lam))
    for lam in (0, 1, 2): print(f"dev no re-attacks lam={lam}: sequence accuracy {run(dv, base(lam))[0]:.3f}, notes/label {run(dv, base(lam))[1]:.2f}")
    FN = {id(d): snap.decode(d[2], d[3] > .5, d[4], None) for d in dv}; FF = {id(d): feats(d[1], d[3]) for d in dv}; res = []
    g0 = globals()
    for dp in (2., 3., 4., 6.):
        for pdp in (.06, .12, .25):
            for fx in (.5, 1., 2.):
                for th in (1.2, 1.6, 2., 2.6):
                    par = dict(depth=dp, pdip=pdp, flux=fx, gap=.1, th=th); r = []
                    for d in dv:
                        N = []
                        for s, e, n in FN[id(d)]:
                            c = [int(s * 100)] + reattacks(FF[id(d)], int(s * 100), int(e * 100), par) + [int(e * 100)]; N += [[u / 100, w / 100, n] for u, w in zip(c[:-1], c[1:])]
                        r.append(score(N, d)[:2])
                    res.append((*np.mean(r, 0), par))
                if len(res) % 48 == 0: print(len(res), round(max(res, key=lambda z: z[0])[0], 3), flush=True)
    res.sort(key=lambda z: -z[0]); [print(round(a, 3), round(b, 2), p) for a, b, p in res[:4]]; best = res[0][2]
    print("TEST without", run(te, base(None)).round(3), "with", run(te, lambda d: notes(d[1], d[2], d[3], d[4], None, best)).round(3)); (S.C.parent / "reattack.json").write_text(json.dumps(best))
