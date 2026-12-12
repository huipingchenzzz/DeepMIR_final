"""Where does the hummed tune get lost? hum pitch curve (moved to song key and speed) vs planned notes vs generated lead, 20 demo songs."""
from render_v8 import *
IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; T = np.arange(START, END, .01)
def roll(N): 
    z = np.full(len(T), np.nan)
    for x, y, p in N: z[(T >= x) & (T < y)] = p
    return z
def cmp(h, n, tol_s=0):
    """h: true curve; -> share of sung time covered by a note, right pitch class within .6 st among sung time, same incl. +-0.1 s tolerance, octave-true interval to the neighbours (contour)"""
    v = ~np.isnan(h); cov = (~np.isnan(n))[v].mean(); d = lambda a_, b_: np.abs((a_ - b_ + 6) % 12 - 6) < .7; m = np.zeros(len(h), bool); m0 = None
    for s in range(-10, 11, 2):
        q = d(h, np.roll(n, s)); q[np.isnan(h) | np.isnan(np.roll(n, s))] = False; m |= q
        if s == 0: m0 = q
    return cov, m0[v].mean(), m[v].mean()
def hum_curve(it, shift):
    y = sf.read(K.DST / "items" / it["id"] / "hum.flac", dtype="float32")[0]; x, p = snap.track(librosa.resample(y, orig_sr=SR, target_sr=16000)); v = p > .5; tu = snap.tuning(x, v); t = START + np.arange(len(x)) / 100 * it["hum_rate"]; z = np.where(v, x - tu + shift, np.nan); j = np.clip(np.searchsorted(t, T), 0, len(x) - 1); return z[j], (x, p, tu)
if __name__ == "__main__":
    from beat_this.inference import Audio2Beats
    BT = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); R = []
    for q in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = q.name; it = IDX[i]; V = json.loads((q / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; g, _ = song_grid(BT(org, SR)[0]); N = snap_notes(it, v, V["key"], g); h, _ = hum_curve(it, v["shift"]); ref = roll(it["ref_notes"]); s = json.loads((OUT8 / "metrics.json").read_text()); s = next(x["seed"] for x in s if x["id"] == i and x["ver"] == "piano")
        y = librosa.resample(sf.read(OUT8 / i / f"lead_piano_{s}.flac", dtype="float32")[0][a:b].mean(1), orig_sr=SR, target_sr=16000); lx, lp = snap.track(y); L = np.where(lp > .4, lx, np.nan)[:len(T)]; L = np.pad(L, (0, len(T) - len(L)), constant_values=np.nan)
        r = dict(hum_ref=cmp(ref, h), hum_notes=cmp(h, roll(N)), ref_notes=cmp(ref, roll(N)), hum_lead=cmp(h, L), notes_lead=cmp(roll(N), L)); R.append(r); print(f"{i[:26]:27s} n hum-plan {len(N):3d} ref {len(it['ref_notes']):3d} shift {v['shift']:+d} true {it['true_shift']:+d} rng {min(n[2] for n in N)}-{max(n[2] for n in N)} | " + " ".join(f"{k} " + "/".join(f"{x:.2f}" for x in z) for k, z in r.items()), flush=True)
    for k in R[0]: print("MEAN", k, "covered / right now / right within 0.1 s", np.mean([r[k] for r in R], 0).round(3))
