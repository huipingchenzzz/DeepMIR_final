"""Choosing the transposition that fits a new melody into an existing song.
Benchmark on POP909 (single-key songs). Songs <=600 fit the small statistics, the rest test.
Tests: same  = the song's own removed melody (truth exact: shift 0)
       cross = melody taken from another song (truth from both songs' key labels, scale level)
       +noise = 10% notes +-1 semitone, 10% dropped, timing offset up to +-1 beat, +-5% tempo
Methods:
  hist_corr  : pitch-class histogram vs Krumhansl profile of the context key   (pilot 1-3 method)
  learned_pc : same idea, log-likelihood under pitch-class profile learned from POP909
  viterbi    : hand-set chord planner of plan_chords.py, best path score
  hmm        : sum over all chord paths through the gap, tied to chords at both seams,
               key given by label
  hmm_nokey  : same, key not given, inferred from the context chords
  combo      : learned_pc + hmm, one weight fitted on the training songs
"""
import json, sys
import numpy as np
from pathlib import Path
from scipy.special import logsumexp
ROOT = Path("/home/md-531-3080/Desktop/DeepMIR_final"); D = ROOT / "data/pop909/x/POP909"
PC = {n: i for i, n in enumerate(["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"])}
PC.update({"C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10, "Cb": 11, "Fb": 4, "E#": 5, "B#": 0})
KK = [np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
      np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])]
SHIFTS = list(range(-6, 6)); STATS = ROOT / "data/pop909/key_stats.npz"


def chord_id(lab):
    if lab[0] == "N": return -1
    r, q = lab.split(":"); return PC[r] + (12 if q.startswith(("min", "dim", "hdim")) else 0)


def load():
    import pretty_midi
    out = {}
    for d in sorted(D.glob("[0-9]*")):
        keys = [l.split() for l in (d / "key_audio.txt").read_text().splitlines() if l.strip()]
        if len({k[2] for k in keys}) != 1: continue
        t, md = keys[0][2].split(":")
        pm = pretty_midi.PrettyMIDI(str(d / f"{d.name}.mid"))
        mel = [n for i in pm.instruments if i.name.strip() == "MELODY" for n in i.notes]
        bt = np.array([float(l.split()[0]) for l in (d / "beat_midi.txt").read_text().splitlines() if l.strip()])
        if len(mel) < 40 or len(bt) < 100: continue
        ch = [l.split() for l in (d / "chord_midi.txt").read_text().splitlines() if l.strip()]
        cb = np.full(len(bt), -1); mid = bt + .5 * np.diff(bt, append=bt[-1] + np.diff(bt)[-1])
        for s, e, lab in ch: cb[(mid >= float(s)) & (mid < float(e))] = chord_id(lab)
        pos = lambda x: np.interp(x, bt, np.arange(len(bt)))
        out[int(d.name)] = dict(key=(PC[t], int(md == "min")), chords=cb,
                                mel=np.array([(pos(n.start), pos(n.end), n.pitch) for n in mel]))
    return out


def relmaj(k): return (k[0] + (3 if k[1] else 0)) % 12
def deg(c, t): return (c % 12 - t) % 12 + 12 * (c // 12)              # chord relative to tonic t


def fit(songs):
    tr = np.full((2, 24, 24), .05); st = np.full((2, 24), .5); em = np.full((2, 12), .5); pr = np.full((2, 12), .5)
    for s in songs:
        t, m = s["key"]; c = s["chords"]
        for a, b in zip(c, c[1:]):
            if a >= 0 and b >= 0: tr[m, deg(a, t), deg(b, t)] += 1
        for x in c[c >= 0]: st[m, deg(x, t)] += 1
        for a, b, p in s["mel"]:
            pr[m, int(p - t) % 12] += min(b - a, 4)
            x = c[min(int(a), len(c) - 1)]
            if x >= 0: em[x // 12, int(p - x % 12) % 12] += min(b - a, 4)
    n = lambda z: np.log(z / z.sum(-1, keepdims=True))
    return dict(tr=n(tr), st=n(st), em=n(em), pr=n(pr))


def weights(notes, n):  # beats x 12 durations (beats)
    W = np.zeros((n, 12))
    for a, b, p in notes:
        for i in range(max(0, int(a)), min(n, int(np.ceil(b)))): W[i, int(p) % 12] += max(0, min(b, i + 1) - max(a, i))
    return W


def f_hist(W, key):
    h = W.sum(0); P = np.roll(KK[key[1]], key[0]); return np.array([np.corrcoef(np.roll(h, s), P)[0, 1] for s in SHIFTS])
def f_pc(W, key, S):
    h = W.sum(0); P = np.roll(S["pr"][key[1]], key[0]); return np.array([np.roll(h, s) @ P for s in SHIFTS])


def key_mats(S, key):
    t, m = key; i = np.array([deg(c, t) for c in range(24)]); return S["st"][m][i], S["tr"][m][np.ix_(i, i)]


def emis(W, S):
    E = np.stack([np.roll(S["em"][c // 12], c % 12) for c in range(24)], 1)      # 12 x 24
    return np.stack([np.roll(W, s, 1) @ E for s in SHIFTS])                      # shifts x beats x 24


def forward(em, S, key, pre, post, lam, best=False):
    st, A = key_mats(S, key); p = pre[pre >= 0]; q = post[post >= 0]
    v = (A[p[-1]] if len(p) else st)[None] + lam * em[:, 0]
    red = np.max if best else logsumexp
    for i in range(1, em.shape[1]): v = red(v[:, :, None] + A[None], axis=1) + lam * em[:, i]
    return red(v + (A[:, q[0]][None] if len(q) else 0), axis=1)


def f_hmm(W, S, key, pre, post, lam, _c={}):
    return forward(emis(W, S), S, key, pre, post, lam)


def f_nokey(W, S, pre, post, lam):
    lp = []
    for m in (0, 1):
        for t in range(12):
            st, A = key_mats(S, (t, m)); l = 0
            for seg in (pre, post):
                s = seg[seg >= 0]
                if len(s): l += st[s[0]] + A[s[:-1], s[1:]].sum()
            lp.append((l, (t, m)))
    z = logsumexp([l for l, _ in lp]); e = emis(W, S); top = sorted(lp, reverse=True)[:4]
    return logsumexp([l - z + forward(e, S, k, pre, post, lam) for l, k in top], axis=0)


def f_viterbi(W, key, pre, post):
    """plan_chords.py scoring on a 2-beat grid."""
    TRI = [[(r + k) % 12 for k in ((0, 4, 7) if q == 0 else (0, 3, 7))] for q in (0, 1) for r in range(12)]
    hist = np.full(24, .3); tr = np.full((24, 24), .15)
    for seg in (pre, post):
        s = seg[seg >= 0]
        for c in s: hist[c] += .5
        for a, b in zip(s, s[1:]):
            if a != b: tr[a, b] += 1
    for a in range(24):
        for b in range(24):
            if (b % 12 - a % 12) % 12 in (5, 7): tr[a, b] += .15
        tr[a, a] += .3
    ltr = np.log(tr / tr.sum(1, keepdims=True)); sc = {(key[0] + x) % 12 for x in ([0, 2, 3, 5, 7, 8, 10] if key[1] else [0, 2, 4, 5, 7, 9, 11])}
    base = .5 * np.log(hist / hist.sum()) + 1.5 * np.array([all(p in sc for p in t) for t in TRI])
    U = W[:len(W) // 2 * 2].reshape(-1, 2, 12).sum(1); U = U / np.maximum(U.sum(1, keepdims=True), 1e-6)
    M = np.zeros((12, 24))
    for c, t in enumerate(TRI): M[t, c] = 5
    p, q = pre[pre >= 0], post[post >= 0]; out = []
    for s in SHIFTS:
        E = np.roll(U, s, 1) @ M + base; v = E[0] + (ltr[p[-1]] if len(p) else 0)
        for e in E[1:]: v = (v[:, None] + ltr).max(0) + e
        out.append((v + (ltr[:, q[0]] if len(q) else 0)).max())
    return np.array(out)


def samples(songs, ids, rng, kind, noise, G=32, C=24):
    for i in ids:
        s = songs[i]; n = len(s["chords"])
        for _ in range(20):
            g = int(rng.integers(C, n - G - C)); pre, post = s["chords"][g - C:g], s["chords"][g + G:g + G + C]
            src, g2, truth = s, g, 0
            if kind == "cross":
                j = i
                while j == i: j = int(rng.choice(ids))
                src = songs[j]; g2 = int(rng.integers(0, len(src["chords"]) - G)); truth = (relmaj(s["key"]) - relmaj(src["key"])) % 12
            nt = [(a - g2, min(b - g2, G), p) for a, b, p in src["mel"] if g2 <= a < g2 + G]
            if len(nt) >= 12 and (pre >= 0).sum() > 8 and (post >= 0).sum() > 8: break
        else: continue
        if noise:
            o, k = rng.uniform(-1, 1), rng.uniform(.95, 1.05)
            nt = [(a * k + o, b * k + o, p + (rng.choice([-1, 1]) if rng.random() < .1 else 0)) for a, b, p in nt if rng.random() > .1]
        yield weights(nt, G), s["key"], pre, post, truth


def feats(smp, S, lam):
    W, key, pre, post, truth = smp
    return dict(hist_corr=f_hist(W, key), learned_pc=f_pc(W, key, S), viterbi=f_viterbi(W, key, pre, post),
                hmm=f_hmm(W, S, key, pre, post, lam), hmm_nokey=f_nokey(W, S, pre, post, lam)), truth


if __name__ == "__main__":
    songs = load(); tr = [i for i in songs if i <= 600]; te = [i for i in songs if i > 600]
    print(f"{len(songs)} single-key songs, train {len(tr)}, test {len(te)}", flush=True)
    S = fit([songs[i] for i in tr]); rng = np.random.default_rng(0)
    ok = lambda f, t: SHIFTS[int(np.argmax(f))] % 12 == t
    # choose emission weight and combo weight on training songs only
    dev = [x for k in ("same", "cross") for x in samples(songs, tr, rng, k, True)]
    lams = {l: np.mean([ok(f_hmm(W, S, k, a, b, l), t) for W, k, a, b, t in dev]) for l in (.25, .5, 1, 2, 4)}
    lam = max(lams, key=lams.get); F = [feats(x, S, lam) for x in dev]
    ws = {w: np.mean([ok(f["hmm"] + w * f["learned_pc"], t) for f, t in F]) for w in (0, .25, .5, 1, 2, 4)}
    w = max(ws, key=ws.get); print("dev lambda", lams, "combo weight", ws, flush=True)
    np.savez(STATS, lam=lam, w=w, **S)
    M = ["hist_corr", "learned_pc", "viterbi", "hmm", "hmm_nokey", "combo"]; res = {}
    print(f"\n{'test':14s}{'n':>5s}" + "".join(f"{m:>12s}" for m in M) + "   (top-1 shift accuracy)")
    for kind in ("same", "cross"):
        for noise in (False, True):
            R = {m: [] for m in M}; err = {m: [] for m in M}
            for rep in range(3):
                for x in samples(songs, te, np.random.default_rng(100 + rep), kind, noise):
                    f, t = feats(x, S, lam); f["combo"] = f["hmm"] + w * f["learned_pc"]
                    for m in M: R[m].append(ok(f[m], t)); err[m].append((SHIFTS[int(np.argmax(f[m]))] - t) % 12)
            name = kind + ("+noise" if noise else ""); n = len(R["hmm"])
            res[name] = {m: dict(acc=float(np.mean(R[m])), n=n, fifth=float(np.mean(np.isin(err[m], [5, 7])))) for m in M}
            print(f"{name:14s}{n:5d}" + "".join(f"{np.mean(R[m]):12.3f}" for m in M), flush=True)
            print(f"{'  4th/5th err':14s}{'':5s}" + "".join(f"{res[name][m]['fifth']:12.3f}" for m in M), flush=True)
    (ROOT / "outputs/pilot/key_choice_pop909.json").write_text(json.dumps(res, indent=1)); print("DONE")
