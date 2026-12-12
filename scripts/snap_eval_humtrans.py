"""Snapping on 200 real hums (HumTrans), song-wise dev/test halves. Isolates each stage:
 pitch : key given (reference key of the complete song melody), score = pitch-class note sequence accuracy
         1 - edit_distance / n_reference, so label timing errors do not matter
 time  : song grid given = label beat * random tempo factor in [.95, 1.05], start mark +-0.2 s; score = share of
         sequence-matched notes whose onset is within .12 beat of the label position (no realignment)
 `final` uses the frozen snap.P; `tune` / `test` were the first round (parameters later rejected on MUSDB dev)
usage: snap_eval_humtrans.py tune|test"""
import sys, json, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pretty_midi, soundfile as sf, librosa
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
import snap
from key_choice import ROOT, STATS
C = ROOT / "data/snap_cache"; C.mkdir(exist_ok=True); H = ROOT / "data/humtrans"
PR = np.load(STATS)["pr"]


def f0s():
    f = C / "humtrans_f0.npz"; K = json.loads((H / "subset_keys.json").read_text())
    if not f.exists():
        o = {}
        for k in K:
            x, p = snap.track(librosa.load(H / f"wav/{k}.wav", sr=16000)[0]); o[k] = np.stack([x, p])
        np.savez_compressed(f, **o)
    Z = np.load(f); return {k: (Z[k][0].astype(float), Z[k][1] > .5) for k in K}


def refkeys(K):
    f = C / "humtrans_keys.json"
    if not f.exists():
        from key_choice_hum import full_hist
        o = {}
        for k in K:
            h = full_hist(k); s = [(float(h @ np.roll(PR[m], t)), t, m) for m in (0, 1) for t in range(12)]; o[k] = max(s)[1:]
        f.write_text(json.dumps(o))
    return json.loads(f.read_text())


def label(k):
    m = pretty_midi.PrettyMIDI(str(H / f"midi/{k}.mid")); n = sorted(m.instruments[0].notes, key=lambda z: z.start)
    b = 60 / m.get_tempo_changes()[1][0]; return [(z.start, z.end, z.pitch) for z in n], b


def align(a, b):
    """edit distance between pitch-class sequences and matched index pairs"""
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1)); D[:, 0] = range(n + 1); D[0] = range(m + 1)
    for i in range(n):
        for j in range(m): D[i + 1, j + 1] = min(D[i, j] + (a[i] != b[j]), D[i, j + 1] + 1, D[i + 1, j] + 1)
    i, j, M = n, m, []
    while i and j:
        if D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] == b[j - 1]: M.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return D[n, m], M[::-1]


def merge(N):
    """repeated equal neighbours are one event for the pitch score (the label splits them, f0 cannot)"""
    o = []
    for n in N:
        if not o or o[-1][2] % 12 != n[2] % 12: o.append(list(n))
    return o


def one(a):
    k, x, v, hb, key, par, seed = a; L, beat = label(k); Lm = merge(L); q = [n[2] % 12 for n in Lm]; r = {}
    med = lambda N: [(s, e, p) for s, e, p in N]
    import pilot_like
    base = pilot_like.notes(x, v); N0 = snap.decode(x, v, None, par=par)
    dist = lambda N, o: align([(n[2] + o) % 12 for n in merge(N)], q)[0]
    rot = min(range(12), key=lambda o: dist(N0, o))          # singer vs label transposition, from the key-free decode
    prof = np.roll(np.log(np.exp(PR[key[1]]) / np.exp(PR[key[1]]).sum()), key[0] - rot)
    N1 = snap.decode(x, v, prof, par=par)
    for nm, N in (("simple", base), ("viterbi", N0), ("viterbi+key", N1)):
        r["p/" + nm] = max(0, 1 - dist(N, rot) / len(q)); r["n/" + nm] = len(merge(N)) / len(q)
    M = merge(N1)
    if len(M) < 5: return k, r
    _, pairs = align([(n[2] + rot) % 12 for n in M], q)
    if len(pairs) < 4: return k, r
    rg = np.random.default_rng(seed); tb = np.array([n[0] for n in Lm]) / beat + 8; per = beat * rg.uniform(.95, 1.05); start = 8 * per + rg.uniform(-.2, .2); grid = np.arange(400) * per
    i, j = np.array(pairs).T; on = np.array([n[0] for n in M]); sc = lambda b: float(np.mean(np.abs(b[i] - tb[j]) < .12)); md = lambda b: float(np.median(np.abs(b[i] - tb[j])))
    T = snap.snap_time(M, hb, grid, per, start, par, local=False)[0]; B = snap.snap_time(M, hb, grid, per, start, par)[0]
    for nm, q in (("as sung", (on + start) / per), ("tempo+phase", np.array([n[0] for n in T]) / per), ("+beat snap", np.array([n[0] for n in B]) / per)): r["t/" + nm] = sc(q); r["t_med/" + nm] = md(q)
    return k, r


def humbeats(K):
    f = C / "humtrans_beats.json"
    if not f.exists():
        from beat_this.inference import Audio2Beats
        ab = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); o = {}
        for k in K: y, sr = sf.read(H / f"wav/{k}.wav", dtype="float32"); o[k] = [float(b) for b in ab(y if y.ndim == 1 else y.mean(1), sr)[0]]
        f.write_text(json.dumps(o))
    return json.loads(f.read_text())


def run(keys, F, RK, par, ex):
    R = list(ex.map(one, [(k, *F[k], HB[k], RK[k], par, i) for i, k in enumerate(keys)], chunksize=4)); m = sorted({a for _, r in R for a in r})
    return R, {a: float(np.mean([r[a] for _, r in R if a in r])) for a in m}


if __name__ == "__main__":
    F = f0s(); K = list(F); RK = refkeys(K); HB = humbeats(K); songs = sorted({k.split("_")[1] for k in K}); dev = set(songs[::2])
    D = [k for k in K if k.split("_")[1] in dev]; T = [k for k in K if k not in set(D)]; best = C / "params.json"
    with ProcessPoolExecutor(7) as ex:
        if sys.argv[1] == "tune":
            print("dev", len(D), "hums", len(dev), "songs"); par = dict(snap.P); sub = D[::2]
            G = [dict(par, sigma=s, switch=w, lam=l) for s in (.35, .5, .7) for w in (5., 10., 18.) for l in (.75, 1.5, 3., 5.)]
            S = [(run(D, F, RK, g, ex)[1]["p/viterbi+key"], i) for i, g in enumerate(G)]; par = G[max(S)[1]]
            print("pitch grid best", max(S)[0], {a: par[a] for a in ("sigma", "switch", "lam")}, "worst", min(S)[0], flush=True)
            G = [dict(par, sr=a, st=b, sabs=c, sioi=d, lev=(0., e, 3 * e)) for a in (.04, .08, .15) for b in (.05, .09) for c in (.15, .3) for d in (.08, .15, .3) for e in (.2, .5, 1.)]
            S = [(run(D, F, RK, g, ex)[1]["t/tempo+beat snap"], i) for i, g in enumerate(G)]; par = G[max(S)[1]]
            print("time grid best", max(S)[0], {a: par[a] for a in ("sr", "st", "sabs", "sioi", "lev")}, flush=True); best.write_text(json.dumps(par)); keys = D
        elif sys.argv[1] == "final": par = snap.P; keys = T
        else: par = json.loads(best.read_text()); keys = T
        R, m = run(keys, F, RK, par, ex); rng = np.random.default_rng(0); ss = sorted({k.split("_")[1] for k in keys})
        print(sys.argv[1], len(keys), "hums", len(ss), "songs (mean, 95% CI resampling songs)")
        for a in m:
            by = [[r[a] for k, r in R if k.split("_")[1] == s and a in r] for s in ss]; by = [b for b in by if b]
            bs = [np.mean(np.concatenate([by[q] for q in rng.integers(0, len(by), len(by))])) for _ in range(2000)]; print(f"  {a:30s} {m[a]:.3f}  [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
        (ROOT / f"outputs/snap_humtrans_{sys.argv[1]}.json").write_text(json.dumps(dict(par=par, mean=m, items={k: r for k, r in R}), indent=1))
