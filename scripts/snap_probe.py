"""Dev-set diagnosis: reference bias, tempo evidence (note onsets vs Beat This on the hum itself)."""
import json, numpy as np, soundfile as sf, librosa, snap, pilot_like
from snap_eval_musdb import *
items = pick("dev"); St = stats(); f = C / "probe_dev.npz"
if not f.exists():
    from beat_this.inference import Audio2Beats
    ab = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); o = {}
    for it in items:
        p = DST / "items" / it["id"]; v, sr = sf.read(p / "vocal_gap.flac", dtype="float32"); x, pe = snap.track(librosa.resample(v, orig_sr=sr, target_sr=16000)); o[it["id"] + "/x"] = x; o[it["id"] + "/p"] = pe
        h, sr = sf.read(p / "hum.flac", dtype="float32"); o[it["id"] + "/hb"] = ab(h, sr)[0]
    np.savez(f, **o)
Z = {k: v for k, v in np.load(f).items()}; A = {it["id"]: prep(it["id"]) for it in items}
par0 = {**snap.P, **json.loads((C / "params.json").read_text())}
def hit(N, ref, key=None):
    a, b = roll(N), roll(ref); on = b >= 0; n = np.zeros(1600, bool)
    for k in range(-10, 11): n |= np.roll(a, k) == b
    return n[on].mean()
def fref(i):                                                  # segmentation-free reference: the clean vocal's own f0, +-0.5 semitone
    x, v = Z[i + "/x"].astype(float), Z[i + "/p"] > .5; return x - snap.tuning(x, v), v
def fhit(N, i):
    x, v = fref(i); a = roll(N)[:len(x)]; x, v = x[:1600], v[:1600]; a = a[:len(x)]; d = np.abs((x - a + 6) % 12 - 6); return (d[v] < .5)[a[v] >= 0].sum() / v.sum()
if __name__ == "__main__":
    print("1) pitch only, exact timing and shift; reference = old note rule / key-free Viterbi notes / raw f0 +-0.5 st")
    for nm, fn in {"simple": lambda x, v, pr: pilot_like.notes(x, v), "vit no key": lambda x, v, pr: snap.decode(x, v, None, par=par0), **{f"vit lam{l} sw{s} sg{g}": (lambda x, v, pr, l=l, s=s, g=g: snap.decode(x, v, pr, par=dict(par0, lam=l, switch=s, sigma=g))) for l in (1., 2.5, 5.) for s, g in ((6., .5), (10., .7))}}.items():
        r = []
        for it in items:
            i = it["id"]; a = A[i]; x, v = a["x"], a["v"]; g = snap.bridge_grid(a["ctx"]["beats"], S0, S1); per = g[0] if g else .5; c = a["ctx"]
            def seq(lo, hi):
                t = np.arange(lo, hi, per) + per / 2; q = np.full(len(t), -1)
                for s, e, k in c["chords"]: q[(t >= s) & (t < e)] = k
                return q
            pr = np.roll(snap.pc_profile(key_post(St[0], seq(S0 % per, S0), seq(S1, 47.5)), St[0]["pr"]), -it["true_shift"])
            N = [[S0 + s * it["hum_rate"], S0 + e * it["hum_rate"], p + it["true_shift"]] for s, e, p in fn(x, v, pr)]
            xv, vv = Z[i + "/x"].astype(float), Z[i + "/p"] > .5; R2 = [[S0 + s, S0 + e, p] for s, e, p in snap.decode(xv, vv, None, par=dict(par0, switch=8., sigma=.5))]
            r.append((hit(N, it["ref_notes"]), hit(N, R2), fhit(N, i), len(N) / len(R2)))
        print(f"  {nm:22s}", np.round(np.mean(r, 0), 3), flush=True)
    print("2) tempo ratio: share within 1.5% / median abs err"); T = np.array([it["hum_rate"] for it in items]); n = len(items)
    def rep(nm, e): e = np.abs(np.array(e) / T - 1); print(f"  {nm:34s}{np.mean(e < .015):.3f}  {np.median(e):.4f}  worse-than-none {np.mean(e > np.abs(1 / T - 1) + .005):.2f}", flush=True)
    rep("no correction", np.ones(n)); G = {}
    for it in items:
        g = snap.bridge_grid(A[it["id"]]["ctx"]["beats"], S0, S1); G[it["id"]] = g[0] if g else .5
    for sr in (.02, .03, .05, .15):
        for st, w in ((.07, (1, .6, .25)), (.09, (1, .6, .25)), (.07, (1, .8, .6))):
            e = []
            for it in items: a = A[it["id"]]; e.append(snap.fit_tempo(pilot_like.notes(a["x"], a["v"]), G[it["id"]], dict(par0, sr=sr, st=st, w=w))[0])
            rep(f"note onsets sr{sr} st{st} w{w[1]}", e)
    e = []; have = 0
    for it in items:
        hb = Z[it["id"] + "/hb"]; per = G[it["id"]]; r = 1.
        if len(hb) > 6:
            d = np.diff(hb); q = np.median(d); c = [(per / q * m) for m in (.5, 1, 2)]; c = [z for z in c if .92 < z < 1.08]
            if c:
                # refine by line fit over steady runs
                k = np.round(np.cumsum(np.r_[0, d / q])); s = np.polyfit(k, hb, 1)[0]; z = min([per / s * m for m in (.5, 1, 2)], key=lambda z: abs(z - 1)); r = z if .92 < z < 1.08 else c[0]; have += 1
        e.append(r)
    rep(f"Beat This on hum (usable {have}/{n})", e)
