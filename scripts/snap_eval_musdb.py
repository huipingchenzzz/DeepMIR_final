"""Whole snapping chain on MUSDB18 singing used as the hum; key, speed and timing of the truth are exact.
What the method may see: hum audio (transposed, 5% off speed), an approximate start (+-0.2 s), backing OUTSIDE the gap.
One item per song. usage: snap_eval_musdb.py dev|test
Steps (cumulative):
  old      simple notes, old key choice (histogram correlation), placed as sung
  key      + new key choice (context chords + learned profile)
  scale    + key-aware note decoding
  tempo    + tempo ratio and phase fitted to the beat grid
  beat     + per-note 16th grid (full method)
Controls: key_true (simple notes, true shift), full_truekey (full method, true shift), chance (melody of another item).
Scores on the 16 s gap, 10 ms frames where the original singer sings:
  mel      same pitch class at the same moment
  tol      same pitch class within +-100 ms
  onbeat   share of onsets within 12% of a beat of an 8th-note position (chance about .48) of the beats tracked on the UNCUT backing (evaluation only)"""
import sys, json, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf, librosa
from pathlib import Path
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
import snap, pilot_like
from key_choice_auto import stats, key_post, auto_scores, f_hist, weights, SHIFTS, KK
ROOT = Path("/home/md-531-3080/Desktop/DeepMIR_final"); DST = ROOT / "data/musdb_eval"; C = ROOT / "data/snap_cache"; S0, S1 = 14., 30.
(C / "musdb").mkdir(parents=True, exist_ok=True); STEPS = ["old", "key", "scale", "tempo", "beat"]


def pick(split):
    I = json.loads((DST / "index.json").read_text())["items"]; seen, out = set(), []
    for x in I:
        if x["split"] == split and x["song"] not in seen: seen.add(x["song"]); out.append(x)
    return out


def prep(i):
    """cached: hum f0, context beats/chords/key (gap never read), beats of the uncut backing (evaluation only)"""
    import torch; torch.set_num_threads(1)
    from plan_chords import analyse_context, parse_key, SR
    p = DST / "items" / i; f = C / "musdb" / f"{i}.npz"; c = analyse_context(p / "backing.flac", C / "musdb" / f"{i}.ctx.json")
    if not f.exists():
        from beat_this.inference import Audio2Beats
        y, sr = sf.read(p / "hum.flac", dtype="float32"); x, pe = snap.track(librosa.resample(y, orig_sr=sr, target_sr=16000))
        b = librosa.load(p / "backing.flac", sr=SR, mono=True)[0]; full = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)(b, SR)[0]
        from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label
        t = C / "musdb" / f"{i}.wav"; sf.write(t, np.r_[b[:int(S0 * SR)], b[int(S1 * SR):]], SR); k = parse_key(key_prediction_to_label(CNNKeyRecognitionProcessor()(str(t)))); t.unlink()
        np.savez(f, x=x, p=pe, full=full, mk=[int(k[0]), int(k[1] == "minor")])
    h = C / "musdb" / f"{i}.humbeats.npy"
    if not h.exists():
        from beat_this.inference import Audio2Beats
        y, sr = sf.read(p / "hum.flac", dtype="float32"); np.save(h, Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)(y, sr)[0])
    z = np.load(f); return dict(hb=np.load(h), x=z["x"].astype(float), v=z["p"] > .5, full=z["full"], mk=tuple(int(a) for a in z["mk"]), ctx=c)


def chain(it, a, par, St):
    """all variants as note lists in song seconds and song pitch classes"""
    S, lam, w = St; x, v, c = a["x"], a["v"], a["ctx"]; vi = np.flatnonzero(v); x, v = x[vi[0]:vi[-1] + 1], v[vi[0]:vi[-1] + 1]
    start = S0 + vi[0] / 100 * it["hum_rate"] + np.random.default_rng(zlib.crc32(it["id"].encode()) + 1).uniform(-.2, .2)   # user-marked start
    g = snap.bridge_grid(c["beats"], S0, S1); per = g[0] if g else .5
    def seq(lo, hi):
        t = np.arange(lo, hi, per) + per / 2; r = np.full(len(t), -1)
        for s, e, i in c["chords"]: r[(t >= s) & (t < e)] = i
        return r
    pre, post = seq(S0 % per, S0), seq(S1, 47.5); kp = key_post(S, pre, post)
    n0 = pilot_like.notes(x, v); G = max(4, int(np.ceil(len(x) / 100 / per))); W = weights([(s / per, e / per, p) for s, e, p in n0], G)
    sh = dict(old=SHIFTS[int(np.argmax(f_hist(W, a["mk"])))], new=SHIFTS[int(np.argmax(auto_scores(W, S, pre, post, lam, w)["pc_auto"]))], true=it["true_shift"])
    prof = snap.pc_profile(kp, S["pr"]); put = lambda N, s: [[start + a_, start + b_, p + s] for a_, b_, p in N if start + a_ < S1]; o = {}; info = {}
    o["old"], o["key"], o["key_true"] = put(n0, sh["old"]), put(n0, sh["new"]), put(n0, sh["true"])
    for nm, s in (("", sh["new"]), ("_truekey", sh["true"])):
        N = snap.decode(x, v, np.roll(prof, -s), par=par); o["scale" + nm] = put(N, s)
        if g is None or len(N) < 5: o["tempo" + nm] = o["beat" + nm] = o["scale" + nm]; continue
        for k, loc in (("tempo", False), ("beat", True)):
            B, info = snap.snap_time(N, a["hb"] - vi[0] / 100, g[1], per, start, par, local=loc); o[k + nm] = [[q[0], q[1], q[2] + s] for q in B if q[0] < S1]
    return o, dict(sh, ratio=info.get("ratio"), true_ratio=it["hum_rate"], grid=None if g is None else g[1].tolist(), kp=[int(t) for t in kp[0][1]], per=per)


def roll(N):
    r = np.full(1600, -1)
    for s, e, p in N: r[max(0, int(round((s - S0) * 100))):max(0, int(round((e - S0) * 100)))] = int(p) % 12
    return r


def score(N, ref, full):
    a, b = roll(N), roll(ref); on = b >= 0; near = np.zeros(1600, bool)
    for k in range(-10, 11):
        z = np.roll(a, k); near |= z == b
    q = np.interp(np.arange(0, len(full) - .99, .5), np.arange(len(full)), full); tol = .12 * np.median(np.diff(full)); t = np.array([n[0] for n in N if S0 <= n[0] < S1])
    return dict(mel=float((a == b)[on].mean()), tol=float(near[on].mean()), onbeat=float(np.mean(np.abs(t[:, None] - q[None]).min(1) < tol)) if len(t) else 0.)


def main(split):
    items = pick(split); ids = [x["id"] for x in items]; par = snap.P; St = stats()
    with ProcessPoolExecutor(3) as ex: A = list(ex.map(prep, ids))
    R = []; off = []
    for j, (it, a) in enumerate(zip(items, A)):
        if len(a["full"]) < 8: continue
        o, info = chain(it, a, par, St); o["original"] = it["ref_notes"]; o["chance"] = items[(j + 7) % len(items)]["ref_notes"]
        R.append(dict(id=it["id"], song=it["song"], info=info, s={k: score(n, it["ref_notes"], a["full"]) for k, n in o.items()}, notes=o))
        if info["grid"]: g = np.array(info["grid"]); g = g[(g > S0) & (g < S1)]; d = np.abs(a["full"][None] - g[:, None]).min(1); off.append((np.median(d), np.mean(d < .07)))
    rng = np.random.default_rng(0); ix = rng.integers(0, len(R), (4000, len(R))); V = lambda k, m: np.array([r["s"][k][m] for r in R]); ci = lambda x: "[%.3f, %.3f]" % tuple(np.percentile(x[ix].mean(1), [2.5, 97.5]))
    print(f"RESULT {split}: {len(R)} songs"); sh = [r["info"] for r in R]; ok = np.array([(i["new"] - i["true"]) % 12 == 0 for i in sh])
    print("key right: old %.3f new %.3f | tempo ratio within 1.5%%: %.3f (no correction: %.3f) | grid through gap: median err %.0f ms, beats within 70 ms %.3f" % (np.mean([(i["old"] - i["true"]) % 12 == 0 for i in sh]), ok.mean(),
          np.mean([abs(i["ratio"] / i["true_ratio"] - 1) < .015 for i in sh if i["ratio"]]), np.mean([abs(1 / i["true_ratio"] - 1) < .015 for i in sh]), 1000 * np.median([a for a, _ in off]), np.mean([b for _, b in off])))
    for k in STEPS + ["key_true", "scale_truekey", "tempo_truekey", "beat_truekey", "original", "chance"]: print(f"  {k:14s}" + "  ".join(f"{m} {V(k, m).mean():.3f} {ci(V(k, m))}" for m in ("mel", "tol", "onbeat")), flush=True)
    print("paired step gains (tol), true key:"); T = ["key_true", "scale_truekey", "tempo_truekey", "beat_truekey"]
    for a_, b_ in zip(T, T[1:]): d = V(b_, "tol") - V(a_, "tol"); print(f"  {b_:14s}{d.mean():+.3f} {ci(d)}  better/worse {np.sum(d > .01)}/{np.sum(d < -.01)}")
    print("full method, key right / wrong: tol %.3f / %.3f" % (V("beat", "tol")[ok].mean(), V("beat", "tol")[~ok].mean()))
    (ROOT / f"outputs/snap_musdb_{split}.json").write_text(json.dumps(dict(par=par, rows=R), default=lambda o: o.item() if hasattr(o, "item") else list(o)))


if __name__ == "__main__": main(sys.argv[1])
