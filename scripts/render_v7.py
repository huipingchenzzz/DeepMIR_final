"""Version 7: full band continued by whole-bar loops chosen to fit the new melody, melody snapped to the beat,
lead line generated separately as piano or flute. 20 demo songs, true key.
The hum is taken at the song's speed (user hums along to a click); its artificial +-5% speed change is undone."""
from lead import *
import timefit as TF, drum_loop as LP, snap
OUT7 = ROOT / "outputs/v7"; LEADS = ["piano", "flute"]


def snap_notes(it, v, ck, g):
    """hum audio -> key-aware notes -> 16th grid of the song"""
    y = sf.read(K.DST / "items" / it["id"] / "hum.flac", dtype="float32")[0]; x, p = snap.track(librosa.resample(y, orig_sr=SR, target_sr=16000)); r = it["hum_rate"]; s = v["shift"]
    prof = np.roll(H.S["pr"][int(ck[1] == "minor")], int(ck[0]) - s); N = [[q * r, e * r, n] for q, e, n in snap.decode(x, p > .5, prof) if (e - q) > .07]; ix = np.arange(len(g)); on = np.interp([START + n[0] for n in N], g, ix); off = np.interp([START + n[1] for n in N], g, ix)
    q = snap.quantize(on); out = []
    for i, n in enumerate(N):
        e = q[i] + off[i] - on[i]
        if i + 1 < len(N): e = q[i + 1] if on[i + 1] - off[i] < .15 else min(e, q[i + 1])
        t0, t1 = float(np.interp(q[i], ix, g)), float(np.interp(max(e, q[i] + .22), ix, g)); t0, t1 = max(t0, START), min(t1, END - .05)
        if t1 - t0 > .06: out.append([t0, t1, int(n[2] + s)])
    for k in range(len(out) - 1): out[k][1] = min(out[k][1], out[k + 1][0])
    o = octave_shift(np.median([n[2] for n in out])); return [[q, e, n + o] for q, e, n in out if e - q > .04]


def fit_harm(C, notes):
    """how consonant the notes are with a chroma track C (12 x frames, hop 2048) that starts at START"""
    C = C / (C.sum(0, keepdims=True) + 1e-9); s = w = 0.
    for x, y, p in notes:
        i, j = int((x - START) * SR / 2048), int((y - START) * SR / 2048) + 1; z = C[p % 12, max(0, i):j]
        if len(z): s += np.log(z.mean() * 12 + .1) * (y - x); w += y - x
    return s / max(w, 1e-6)


def chroma(y): return librosa.feature.chroma_cqt(y=librosa.resample(y.mean(1), orig_sr=SR, target_sr=22050), sr=22050, hop_length=1024)


def best_loop(y, dr, per, notes, back):
    """whole-bar repeat length: rhythm self-similarity + harmony fit with the melody on this side's half of the gap"""
    E = LP.bands(dr) if np.sqrt((dr ** 2).mean()) > .004 else LP.bands(y); C = chroma(y); T = len(y) / SR; n = int(GAP * SR); mid = START + GAP / 2; N = [x for x in notes if (x[0] >= mid) == back]; c = []
    for k in (4, 8, 12, 16, 24, 32):
        S = k * per
        if S < 1.5 or S > T - 2.5: continue
        l0 = int(round(S * LP.FS)); l = max(range(l0 - 5, l0 + 6), key=lambda q: LP.sim(E[:, q:], E[:, :-q])); r = LP.sim(E[:, l:], E[:, :-l]); L = int(round(S * SR / 2048)); t = int(GAP * SR / 2048)
        G = np.tile(C[:, :L] if back else C[:, -L:], (1, t // L + 2)); G = G[:, -t:] if back else G[:, :t]; h = fit_harm(G, N) if N else 0.
        c.append((r + .6 * h + .04 * np.log2(S), l / LP.FS if abs(l / LP.FS - S) < .02 else S, k, r, h))
    return max(c) if c else None


def warp(z, f):
    """play z at speed f (pitch kept); changes under 0.3% by resampling"""
    if abs(f - 1) < 2e-4: return z
    if abs(f - 1) < .003: n = int(len(z) / f); t = np.arange(n) * f; return np.stack([np.interp(t, np.arange(len(z)), z[:, j]) for j in (0, 1)], 1).astype(np.float32)
    return librosa.effects.time_stretch(z.T, rate=f).T.astype(np.float32)


def band(org, pre_d, post_d, beats, notes, g, p):
    B = np.array(beats); n = int(GAP * SR); pre, post = org[:a], org[b:]; pa, pb = TF.grid(B) and TF.grid.sides; sa, sb = [q / p if abs(q / p - 1) < .03 else 1. for q in (pa, pb)]; x, y = best_loop(pre, pre_d, pa, notes, False), best_loop(post, post_d, pb, notes, True); info = dict(pre=x and [x[2], round(x[3], 2), round(x[4], 2)], post=y and [y[2], round(y[3], 2), round(y[4], 2)], bpm=round(60 / p, 1), stretch=[round(sa, 4), round(sb, 4)])
    if not x and not y: return None, info
    m = int(n * 1.15); X = warp(LP.extend(pre, x[1], m), sa)[:n] if x else None; Y = warp(LP.extend(post, y[1], m, True), sb)[-n:] if y else None
    if X is None or Y is None: return (X if Y is None else Y), info
    j = g[int(np.argmin(np.abs(g - (START + GAP / 2))))]; k = int((j - START - .015) * SR); f = int(.03 * SR); w = np.clip((np.arange(n) - k) / f, 0, 1)[:, None]; info["join"] = round(float(j), 2); return X * np.sqrt(1 - w) + Y * np.sqrt(w), info


def room(y, s=.5, wet=.13):
    rng = np.random.default_rng(1); n = int(s * SR); ir = rng.normal(size=(n, 2)) * np.exp(-6.9 * np.arange(n) / n)[:, None]; ir /= np.sqrt((ir ** 2).sum(0)); import scipy.signal as ss
    return y + wet * np.stack([ss.fftconvolve(y[:, j], ir[:, j])[:len(y)] for j in (0, 1)], 1)


def assemble(org, bd, lead, notes, gain_db=-5.):
    import scipy.signal as ss
    out = org.copy(); n = len(bd); f = int(.015 * SR); G = bd.copy(); r = np.linspace(0, 1, f)[:, None]; out[a:b] = G; e = 0
    L = ss.sosfiltfilt(ss.butter(2, 160, "high", fs=SR, output="sos"), lead, axis=0); m = np.zeros(len(L))
    for x, y, _ in notes: m[int(x * SR):int(y * SR)] = 1
    ref = np.sqrt((bd ** 2).mean()); L = L * ref * 10 ** (gain_db / 20) / (np.sqrt((L[m > 0] ** 2).mean()) + 1e-9); w = np.zeros(len(L)); w[a:b] = 1; q = int(.15 * SR); w[a:a + f] = r[:, 0]; w[b - q:b] = np.linspace(1, 0, q); z = room(L * w[:, None])[:len(out)]
    out[:len(z)] += z; return out * min(1, .99 / np.abs(out).max()), z


def steady(z):
    """tempo steadiness of the result, by an independent beat tracker: share of beat gaps within 6% of the median, 12-32 s"""
    B = steady.t(z, SR)[0]; B = B[(B > 11.5) & (B < 32.5)]; d = np.diff(B); return float((np.abs(d / np.median(d) - 1) < .06).mean()) if len(d) > 5 else np.nan


if __name__ == "__main__":
    OUT7.mkdir(parents=True, exist_ok=True); IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; W = []; H_ = []
    for q in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = q.name; d = OUT7 / i; d.mkdir(exist_ok=True); V = json.loads((q / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; pre_d, post_d = DL.separate(org, OUTL / i)
        B = K.analyse(i)["beats"]; g, p, _ = TF.grid(B); N = snap_notes(IDX[i], v, V["key"], g); bd, info = band(org, pre_d, post_d, B, N, g, p); t = chroma(org[a:b]); rnd = [[x, y, n + 6] for x, y, n in N]
        H_.append((fit_harm(chroma(bd), N), fit_harm(t, N), fit_harm(chroma(bd), rnd))); W.append((i, d, v, V["key"], org, bd, N, g)); print("plan", i, info, len(N), "notes | harmony fit new %.2f original %.2f wrong-key %.2f" % H_[-1], flush=True)
    print("RESULT harmony fit: continued band %.2f | original gap %.2f | same band, melody 6 st off %.2f" % tuple(np.mean(H_, 0)), flush=True)
    if any(not (w[1] / f"lead_{k}.flac").exists() for w in W for k in LEADS):
        G = Lead()
        for i, d, _, _, _, _, N, _ in W:
            for k in LEADS:
                if not (d / f"lead_{k}.flac").exists(): sf.write(d / f"lead_{k}.flac", G(N, K.DST / "items" / i / "backing.flac", INST[k][0], outdir=str(d)), SR); print("[gen]", i, k, flush=True)
        del G; torch.cuda.empty_cache()
    from beat_this.inference import Audio2Beats
    steady.t = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); T = Tagger(); GT = [j for j, l in T.L.items() if l in ("Electric guitar", "Distortion", "Guitar")]; rows = []
    for i, d, v, ck, org, bd, N, g in W:
        A_ = {"original": org, "v6": sf.read(OUT7.parent / "v6" / i / "own_drums_pulse.mp3", dtype="float32")[0]}; leads = {}
        for k in LEADS: A_[k], leads[k] = assemble(org, bd, sf.read(d / f"lead_{k}.flac", dtype="float32")[0], N); sf.write(d / f"v7_{k}.mp3", A_[k], SR)
        for k, y in A_.items():
            n = min(len(y), len(org)); z = y[:n].mean(1); m = measure(z, dict(ref_notes=N, ctx_key=ck)); s = leads.get(k); lt = None
            if s is not None: tg = T(sf.read(d / f"lead_{k}.flac", dtype="float32")[0]); top = [T.L[j] for j in np.argsort(-tg) if T.L[j] not in ("Music", "Musical instrument")][:2]; lt = any(x in INST[k][1] for x in top)
            rows.append(dict(id=i, ver=k, mel=m["mel"], mel_tol=m["mel_tol"], bass=m["bass"], timbre_db=m["timbre_db"], level_db=m["level_db"], steady=steady(z), heard=lt, **{q: x for q, x in quality(z, org[:n].mean(1)).items() if q in ("hiss_db", "drum_dist", "groove")}))
    (OUT7 / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "mel_tol", "bass", "steady", "hiss_db", "drum_dist", "groove", "timbre_db", "level_db"]; print("\nRESULT    " + "".join(f"{k:>11s}" for k in ks))
    for n in ["original", "v6", *LEADS]: r = [x for x in rows if x["ver"] == n]; print(f"{n:10s}" + "".join(f"{np.nanmean([x[k] for x in r]):11.3f}" for k in ks) + (f"   heard as {n}: {sum(x['heard'] for x in r)}/20" if n in LEADS else ""))
    print("DONE")
