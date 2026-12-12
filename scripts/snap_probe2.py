import itertools
from snap_probe import *
import snap_eval_humtrans as HT
# a) one decode setting for both kinds of singer (dev halves only)
F = HT.f0s(); K = list(F); RK = HT.refkeys(K); ss = sorted({k.split("_")[1] for k in K}); D = [k for k in K if k.split("_")[1] in set(ss[::2])]
PRS = {}
for it in items:
    c = A[it["id"]]["ctx"]; per = G_ = (snap.bridge_grid(c["beats"], S0, S1) or (.5,))[0]
    def seq(lo, hi):
        t = np.arange(lo, hi, per) + per / 2; q = np.full(len(t), -1)
        for s, e, k in c["chords"]: q[(t >= s) & (t < e)] = k
        return q
    PRS[it["id"]] = (per, snap.pc_profile(key_post(St[0], seq(S0 % per, S0), seq(S1, 47.5)), St[0]["pr"]))
def hum(k, par):
    return k, HT.one((k, *F[k], RK[k], par, 0))[1]["p/viterbi+key"]
def mus(i, par):
    it = next(x for x in items if x["id"] == i); a = A[i]; N = snap.decode(a["x"], a["v"], np.roll(PRS[i][1], -it["true_shift"]), par=par)
    N = [[S0 + s * it["hum_rate"], S0 + e * it["hum_rate"], p + it["true_shift"]] for s, e, p in N]
    R2 = [[S0 + s, S0 + e, p] for s, e, p in snap.decode(Z[i + "/x"].astype(float), Z[i + "/p"] > .5, None, par=dict(par0, switch=8., sigma=.5))]
    return hit(N, it["ref_notes"]), hit(N, R2)
if __name__ == "__main__":
    print("decode setting: HumTrans-dev sequence acc | MUSDB-dev (ref simple, ref viterbi)")
    with ProcessPoolExecutor(7) as ex:
        for l, s, g in [(1., 6., .5), (2., 6., .5), (3., 6., .5), (1., 4., .5), (2., 4., .5), (1., 8., .5), (2., 8., .5), (3., 8., .6), (5., 10., .7)]:
            p = dict(par0, lam=l, switch=s, sigma=g); h = np.mean([b for _, b in ex.map(hum, D, [p] * len(D), chunksize=4)]); m = np.mean(list(ex.map(mus, [x["id"] for x in items], [p] * len(items), chunksize=4)), 0); print((l, s, g), round(h, 3), np.round(m, 3), "mean", round((h + m.mean()) / 2, 3), flush=True)
    print("tempo fusion: within 1.5% | median err | made worse by >0.5%  | changed"); T = np.array([it["hum_rate"] for it in items]); R = np.exp(np.linspace(-.08, .08, 161)); Hh = np.arange(0, 1, .025); L1, L2 = [], []
    for it in items:
        i = it["id"]; a = A[i]; per = PRS[i][0]; N = snap.decode(a["x"], a["v"], np.roll(PRS[i][1], -it["true_shift"]), par=dict(par0, lam=2., switch=6., sigma=.5)); t = np.array([n[0] for n in N]); d = np.array([n[1] - n[0] for n in N]); w = np.sqrt(np.minimum(d / per, 2)); w /= w.sum()
        u = t[None, None] * R[:, None, None] / per + Hh[None, :, None]; L1.append(((snap._pull(u, .07, (1, .8, .6)) * w).sum(-1) * np.sqrt(len(t))).max(1))
        hb = Z[i + "/hb"]; q = np.zeros(len(R))                # comb: hum beats, mapped to song beats, should be equally spaced at 1, 2 or 1/2 beats
        if len(hb) > 5:
            for m in (.5, 1, 2):
                io = np.concatenate([(hb[k:] - hb[:-k]) / k for k in (1, 2, 4) if len(hb) > k]); z = io[None] * R[:, None] / per * m; q = np.maximum(q, np.exp(-((z - 1) / .012) ** 2 / 2).mean(1))
        L2.append(q)
    L1, L2 = np.array(L1), np.array(L2); pr = lambda sr: -(np.log(R) / sr) ** 2 / 2; one_ = len(R) // 2; best = []
    for a_, b_, sr, gate in itertools.product((0, 1, 2, 4), (0, 2, 5, 10), (.03, .05), (0, .5, 1, 2, 3)):
        if a_ + b_ == 0: continue
        s = a_ * L1 + b_ * L2 + pr(sr); j = s.argmax(1); j = np.where(s[np.arange(len(s)), j] - s[:, one_] < gate, one_, j); e = np.abs(R[j] / T - 1); e0 = np.abs(1 / T - 1); best.append((np.mean(np.minimum(e, .05)), a_, b_, sr, gate, np.mean(e < .015), np.median(e), np.mean(e > e0 + .005), np.mean(j != one_)))
    best.sort(); e0 = np.abs(1 / T - 1); print("  none: mean err %.4f within %.3f" % (np.mean(e0), np.mean(e0 < .015)))
    for b in best[:6] + [x for x in best if x[2] == 0][:2] + [x for x in best if x[1] == 0][:2]: print("  ", "onset w %g, beat w %g, prior %g, gate %g" % b[1:5], np.round([b[0], *b[5:]], 4))
