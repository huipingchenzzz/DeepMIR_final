"""Version 9: the tune follows the hum. Light key snapping, sung timing kept, repeated notes re-attacked; flute follows the hum's pitch curve itself.
Also makes audio-only model fills (no melody) for the context-similarity study."""
from render_v8 import *
from tune_fidelity import notes9
from diag_fidelity import T as TT, roll, cmp, hum_curve
import diag_lag
OUT9 = ROOT / "outputs/v9"; GAPS = .03; SD = {"piano": (1, 7), "flute": (1, 42)}


def curve_notes(h, o):
    """frame-wise semitone path of the hum (glides kept) as many small notes; h = song-key pitch per 10 ms"""
    z = np.round(h); z = np.where(np.isnan(h), -1, z); e = np.r_[0, np.flatnonzero(np.diff(z)) + 1, len(z)]; N = [[START + u / 100, START + w / 100, int(z[u]) + o] for u, w in zip(e[:-1], e[1:]) if z[u] > 0 and w - u >= 3]
    for k in range(len(N) - 1):
        if N[k + 1][0] - N[k][1] < .04: N[k][1] = N[k + 1][0]
    return N


if __name__ == "__main__":
    W, BT, IDX = prepare(); G = None; rows = []
    for w in W:
        i = w["id"]; it = IDX[i]; w["d9"] = d = OUT9 / i; d.mkdir(parents=True, exist_ok=True); y = librosa.resample(sf.read(K.DST / "items" / i / "hum.flac", dtype="float32")[0], orig_sr=SR, target_sr=16000); h, (x, p, _) = hum_curve(it, w["shift"]); w["h"] = h
        N = notes9(y, x, p, it["hum_rate"], w["shift"], w["key"], w["g"], .5, 0.); o = octave_shift(np.median([n[2] for n in N])); w["N9"] = [[s, e, n + o] for s, e, n in N]; w["C9"] = curve_notes(h, o)
        # a short silence before a repeated pitch makes the model strike the note again
        w["G9"] = [[s, (e - GAPS if k + 1 < len(N) and w["N9"][k + 1][2] == n and w["N9"][k + 1][0] - e < .02 and e - s > .1 else e), n] for k, (s, e, n) in enumerate(w["N9"])]
    G = Lead()
    for w in W:
        for k in SD:
            for s in SD[k]:
                f = w["d9"] / f"lead_{k}_{s}.flac"
                if not f.exists(): sf.write(f, G(w["G9"] if k == "piano" else w["C9"], K.DST / "items" / w["id"] / "backing.flac", TXT[k], seed=s, outdir=str(w["d9"])), SR)
        f = w["d9"] / "fill_nomelody.flac"
        if not f.exists(): sf.write(f, G([], K.DST / "items" / w["id"] / "backing.flac", "", ctx=True, seed=42, outdir=str(w["d9"])), SR)
        print("[gen]", w["id"], flush=True)
    del G; torch.cuda.empty_cache(); TG = Tagger()
    def lead_curve(y): z = librosa.resample(y[a:b].mean(1), orig_sr=SR, target_sr=16000); x, p = snap.track(z); L = np.where(p > .4, x, np.nan)[:len(TT)]; return np.pad(L, (0, len(TT) - len(L)), constant_values=np.nan)
    CV = {}
    for w in W:
        i, N = w["id"], w["N9"]; old = {x["ver"]: x["seed"] for x in json.loads((OUT8 / "metrics.json").read_text()) if x["id"] == i}
        for k in SD:
            C = []
            for s in SD[k]:
                y = sf.read(w["d9"] / f"lead_{k}_{s}.flac", dtype="float32")[0]; L = lead_curve(y); m = cmp(w["h"], L); tg = TG(y); top = [TG.L[j] for j in np.argsort(-tg) if TG.L[j] not in ("Music", "Musical instrument")][:2]; hd = any(x in INST[k][1] for x in top); C.append((m[1] + m[2] + .3 * hd, s, hd, y, L, m))
            _, s, hd, y, L, m = max(C, key=lambda z: z[0]); y8 = sf.read(OUT8 / i / f"lead_{k}_{old[k]}.flac", dtype="float32")[0]; L8 = lead_curve(y8); m8 = cmp(w["h"], L8); bd, info = band8(w["org"], *DL.separate(w["org"], OUTL / i), w["g"], N); out, z, B_ = mix(w["org"], bd, y, N); sf.write(w["d9"] / f"v9_{k}.mp3", out, SR)
            solo = np.zeros_like(w["org"]); solo[a:b] = (z / (np.abs(z).max() + 1e-9) * .7)[a:b]; sf.write(w["d9"] / f"solo_{k}.mp3", solo, SR); CV[(i, k, "v9")] = L; CV[(i, k, "v8")] = L8
            rows.append(dict(id=i, ver=k, seed=s, heard=hd, hum9=m, hum8=m8, aud=audible(z, B_, N))); print("[mix]", i, k, s, hd, np.round(m8, 2), "->", np.round(m, 2), flush=True)
        hy = sf.read(K.DST / "items" / i / "hum.flac", dtype="float32")[0]; ha = librosa.effects.pitch_shift(librosa.effects.time_stretch(hy, rate=1 / it["hum_rate"]) if False else librosa.effects.time_stretch(hy, rate=len(hy) / (GAP * SR)), sr=SR, n_steps=w["shift"]); z = np.zeros(len(w["org"]), np.float32); n = min(len(ha), b - a); z[a:a + n] = ha[:n] * .8; sf.write(w["d9"] / "hum_aligned.mp3", z, SR)
    (OUT9 / "metrics.json").write_text(json.dumps(rows, default=float)); ids = [w["id"] for w in W]
    for k in SD:
        r = [x for x in rows if x["ver"] == k]; print(f"RESULT {k}: instrument heard {sum(x['heard'] for x in r)}/20; tune vs hum covered/right now/within .1s: v8 {np.mean([x['hum8'] for x in r], 0).round(3)} -> v9 {np.mean([x['hum9'] for x in r], 0).round(3)}; worst song {min(x['hum8'][1] for x in r):.2f} -> {min(x['hum9'][1] for x in r):.2f}; audible {np.mean([x['aud'] for x in r], 0).round(2)}")
        for v in ("v8", "v9"):                                                             # which of the 20 hums is this lead? (time-locked, right instant)
            S = np.array([[cmp(w["h"], CV[(i, k, v)])[1] for w in W] for i in ids]); print("   ", v, "identified as its own hum:", int((S.argmax(1) == np.arange(len(ids))).sum()), "/", len(ids), "margin to best other %.2f" % np.mean([S[j, j] - np.delete(S[j], j).max() for j in range(len(ids))]))
    print("DONE")
