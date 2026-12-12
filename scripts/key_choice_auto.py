"""Fully automatic variants: song key is never given, only context chords. Paired test by song."""
from key_choice import *


def key_post(S, pre, post, top=24):
    lp = []
    for m in (0, 1):
        for t in range(12):
            st, A = key_mats(S, (t, m)); l = 0
            for seg in (pre, post):
                s = seg[seg >= 0]
                if len(s): l += st[s[0]] + A[s[:-1], s[1:]].sum()
            lp.append((l, (t, m)))
    z = logsumexp([l for l, _ in lp]); return [(l - z, k) for l, k in sorted(lp, reverse=True)[:top]]


def auto_scores(W, S, pre, post, lam, w):
    """context-only key posterior; returns dict of shift scores"""
    kp = key_post(S, pre, post); e = emis(W, S)
    pc = logsumexp([l + lam * f_pc(W, k, S) for l, k in kp], axis=0)
    hm = logsumexp([l + forward(e, S, k, pre, post, lam) for l, k in kp[:4]], axis=0)
    cb = logsumexp([l + forward(e, S, k, pre, post, lam) + w * f_pc(W, k, S) for l, k in kp[:4]], axis=0)
    return dict(hist_auto=f_hist(W, kp[0][1]), pc_auto=pc, hmm_auto=hm, combo_auto=cb)


def stats():
    z = np.load(STATS); return {k: z[k] for k in ("tr", "st", "em", "pr")}, float(z["lam"]), float(z["w"])


if __name__ == "__main__":
    S, lam, w = stats(); songs = load(); te = [i for i in songs if i > 600]; out = {}
    M = ["hist_auto", "pc_auto", "hmm_auto", "combo_auto"]; rng = np.random.default_rng(0)
    print(f"{'test':14s}" + "".join(f"{m:>12s}" for m in M) + "   combo-pc [95% CI, songs resampled]")
    for kind in ("same", "cross"):
        for noise in (False, True):
            R = np.array([[[SHIFTS[int(np.argmax(v))] % 12 == x[4] for v in auto_scores(*x[:1], S, x[2], x[3], lam, w).values()]
                           for x in samples(songs, te, np.random.default_rng(100 + r), kind, noise)] for r in range(3)], float).mean(0)
            d = R[:, 3] - R[:, 1]; b = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            n = kind + ("+noise" if noise else ""); out[n] = dict(zip(M, R.mean(0)))
            print(f"{n:14s}" + "".join(f"{v:12.3f}" for v in R.mean(0)) + f"   {d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]", flush=True)
    (ROOT / "outputs/pilot/key_choice_auto.json").write_text(json.dumps(out, indent=1))
