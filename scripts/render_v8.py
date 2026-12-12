"""Version 8: beat times of the removed part are read from the original (timing only, replacement use case), band is placed beat by beat
on them, lead is mixed as loud as a real singer. `python render_v8.py plan` only checks timing; without argument renders everything."""
import sys
from render_v7 import *
import render_v7 as R7, grid2, scipy.signal as ss
from scipy.ndimage import gaussian_filter1d
OUT8 = ROOT / "outputs/v8"; SEEDS = {"piano": (42, 1, 7), "flute": (42, 1)}; LEAD_DB = -0.5; DUCK_DB = -2.
TXT = {"piano": "Solo grand piano playing a bright, clear lead melody with strong attacks, clean studio recording, no other instruments.", "flute": INST["flute"][0]}


def chain(B, p, t0, fwd, tol=.17):
    """walk from t0 beat by beat, taking the tracked beat near each prediction, else the prediction itself -> times, hits"""
    t, q, out, hit = t0, p, [], 0; s = 1 if fwd else -1
    while 0 < t + s * q < TOTAL:
        z = t + s * q; b_ = B[np.argmin(np.abs(B - z))]; ok = abs(b_ - z) < tol * q
        if ok: q = float(np.clip(.85 * q + .15 * abs(b_ - t), p * .95, p * 1.05)); z = b_; hit += 1
        t = z; out.append(t)
    return out, hit


def song_grid(B):
    """even, complete beat list of the whole song from raw tracked beats (stray, missing and doubled beats repaired)"""
    B = np.asarray(B, float); d = np.diff(B); d = d[(d > .2) & (d < 1.6)]; c = []
    P = {round(float(np.median(d)), 3)}; h = np.histogram(d, np.arange(.2, 1.62, .04)); P |= {round(float(h[1][j] + .02), 3) for j in np.argsort(-h[0])[:3] if h[0][j] > .12 * len(d)}
    for p in P:
        for t0 in B[:: max(1, len(B) // 12)]:
            f, x = chain(B, p, t0, True); r, y = chain(B, p, t0, False); g = np.array(r[::-1] + [t0] + f); G = np.arange(0, 47, .01); cover = (np.abs(g[:, None] - B[None]).min(1) < .05).mean(); used = (np.abs(B[:, None] - g[None]).min(1) < .05).mean(); c.append((cover + .7 * used, g))
    s, g = max(c, key=lambda z: z[0]); k = np.arange(len(g)); w = 4                        # remove the 20 ms steps of the tracker, keep slow tempo change
    g2 = np.array([np.polyval(np.polyfit(k[max(0, j - w):j + w + 1] - j, g[max(0, j - w):j + w + 1], 1), 0) for j in k]); return g2, float(s / 1.7)


def place(src, g, k, right, n, fade=.012, tol=.008):
    """continue src into the gap by repeating k beats; every repeated beat starts at the song's own beat time g. Cuts only when timing is >8 ms off."""
    idx = lambda t: np.interp(t, g, np.arange(len(g))); tm = lambda u: np.interp(u, np.arange(len(g)), g); out = np.zeros((n, 2), np.float32); f = int(fade * SR); cuts = 0
    js = [START] + [x - .012 for x in g if START + .05 < x - .012 < END - .05] + [END]; off = None; prev = None
    u0, u1 = float(idx(START)), float(idx(END))
    for t0, t1 in zip(js[:-1], js[1:]):
        u = float(idx(t0 + .012)) if t0 > START else u0
        m = (int(np.ceil((u1 - u) / k - 1e-6)) if right else int(np.floor((u - u0) / k + 1e-6)) + 1); m = max(m, 1); us = u + m * k if right else u - m * k
        if not (0 <= us <= len(g) - 1): return None, 0
        s = float(tm(us)) - (.012 if t0 > START else 0.); s = s if right else min(s, START - .02); o = s - t0
        if off is None or abs(o - off) > tol:                                              # new cut: align waveforms within +-4 ms, cross-fade
            i0, i1 = int(t0 * SR), int(t1 * SR) + f; p0 = int(s * SR)
            if off is not None:
                q = prev_tail(src, t0, off, f)
                if q is not None and len(q) == f:
                    R = range(-176, 177, 4); c = [float((src[p0 + r:p0 + r + f] * q).sum()) / (np.sqrt((src[p0 + r:p0 + r + f] ** 2).sum()) + 1e-6) if p0 + r >= 0 and p0 + r + f <= len(src) else -9. for r in R]; p0 += list(R)[int(np.argmax(c))]
            off = p0 / SR - t0; cuts += 1; new = True
        else: new = False
        i0, i1 = int(round(t0 * SR)), int(round(t1 * SR)) + f; p0 = int(round((t0 + off) * SR)); z = src[max(p0, 0):p0 + i1 - i0]; z = np.pad(z, ((0, i1 - i0 - len(z)), (0, 0))); e = np.ones(len(z)); a0 = i0 - a
        if t0 > START: e[:f] = np.sqrt(np.linspace(0, 1, f)) if new else np.linspace(0, 1, f)
        e[-f:] = e[-f:] * (1 if t1 >= END else 1)
        if t0 > START: w = np.linspace(1, 0, f); out[a0:a0 + f] *= (np.sqrt(w) if new else w)[:len(out[a0:a0 + f]), None]
        m_ = min(len(z), n - a0); out[a0:a0 + m_] += z[:m_] * e[:m_, None]
    return out, cuts


def prev_tail(src, t, off, f):
    p = int(round((t + off) * SR)); return src[p:p + f] if p >= 0 else None


def blank(org):
    """song with the gap silenced: what may be copied from"""
    z = org.copy(); z[a:b] = 0; return z


def band8(org, pre_d, post_d, g, notes):
    p = float(np.median(np.diff(g[(g > START - 4) & (g < END + 4)]))); S = blank(org); n = int(GAP * SR); lp, rp = float(np.median(np.diff(g[g < START]))), float(np.median(np.diff(g[g > END]))); x, y = best_loop(org[:a], pre_d, lp, notes, False), best_loop(org[b:], post_d, rp, notes, True); info = dict(pre=x and [x[2], round(x[3], 2), round(x[4], 2)], post=y and [y[2], round(y[3], 2), round(y[4], 2)])
    X, cx = place(S, g, x[2], False, n) if x else (None, 0); Y, cy = place(S, g, y[2], True, n) if y else (None, 0); info["cuts"] = [cx, cy]
    if X is None and Y is None: return None, info
    if X is None or Y is None: return (X if Y is None else Y), info
    j = g[int(np.argmin(np.abs(g - (START + GAP / 2))))]; k = int((j - START - .015) * SR); f = int(.03 * SR); w = np.clip((np.arange(n) - k) / f, 0, 1)[:, None]; return X * np.sqrt(1 - w) + Y * np.sqrt(w), info


MID = ss.butter(2, [500, 5000], "band", fs=SR, output="sos")
def loud(y, m): z = ss.sosfilt(MID, y, axis=0); e = (z ** 2).mean(1); return 10 * np.log10(e[m].mean() + 1e-12)


def mix(org, bd, lead, notes, lead_db=LEAD_DB, duck_db=DUCK_DB):
    """even out the lead note by note, set it `lead_db` above the band between 0.5 and 5 kHz (real singers: +2.6 median), dip that range of the band"""
    L = ss.sosfiltfilt(ss.butter(2, 160, "high", fs=SR, output="sos"), lead, axis=0)[:len(org)]; L = np.pad(L, ((0, len(org) - len(L)), (0, 0))); m = np.zeros(len(L))
    for x, y, _ in notes: m[int(x * SR):int(y * SR)] = 1
    M = m > 0; env = np.sqrt(gaussian_filter1d((L ** 2).mean(1)[::64], 12) + 1e-12); ref = np.sqrt((env[M[::64]] ** 2).mean()); gn = np.clip(20 * np.log10(ref / env) * .65, -9, 12); act = gaussian_filter1d(np.maximum(m[::64], .0), 14); gn = gaussian_filter1d(np.where(act > .3, gn, np.minimum(gn, 0) - 8), 10)
    up = lambda v: np.interp(np.arange(len(L)), np.arange(len(v)) * 64, v); L = L * 10 ** (up(gn) / 20)[:, None]; w = np.zeros(len(L)); f = int(.015 * SR); q = int(.15 * SR); w[a:b] = 1; w[a:a + f] = np.linspace(0, 1, f); w[b - q:b] = np.linspace(1, 0, q); L = L * w[:, None]
    Z = org.copy(); Z[a:b] = bd; dk = 1 - (1 - 10 ** (duck_db / 20)) * np.clip(up(gaussian_filter1d(m[::64], 60)), 0, 1) * w; mid = ss.sosfiltfilt(ss.butter(1, [500, 4500], "band", fs=SR, output="sos"), Z, axis=0); B_ = Z + mid * (dk - 1)[:, None]
    le = gaussian_filter1d((ss.sosfilt(MID, B_, axis=0) ** 2).mean(1)[a:b][::64], 1.2 * SR / 64) + 1e-12; cv = np.clip(10 * np.log10(le / le.mean()) * .8, -14, 4); L[a:b] *= 10 ** (np.interp(np.arange(b - a), np.arange(len(cv)) * 64, cv) / 20)[:, None]      # follow the band's own loud and quiet parts
    s = loud(B_, M) + lead_db - loud(L, M); z = room(L * 10 ** (s / 20), wet=.1)[:len(org)]; y = B_ + z; pk = np.abs(y).max(); y = np.tanh(y / max(pk, 1) * 1.) / np.tanh(1.) if pk > 1.6 else y * min(1, .99 / pk); return y, z * min(1, .99 / pk), B_ * min(1, .99 / pk)


def audible(z, B_, notes):
    """share of notes whose first three partials are louder than the band in the same bins; median margin"""
    P = [np.abs(librosa.stft(v.mean(1), n_fft=4096, hop_length=512)) ** 2 for v in (z, B_)]; f = librosa.fft_frequencies(sr=SR, n_fft=4096); o = []
    for x, y, p in notes:
        f0 = 440 * 2 ** ((p - 69) / 12); u, w = int(x * SR / 512), max(int(x * SR / 512) + 1, int(y * SR / 512)); k = np.unique(np.concatenate([np.where(np.abs(f - f0 * n) < max(15, f0 * n * .03))[0] for n in (1, 2, 3)])); o.append(10 * np.log10((P[0][k, u:w].sum() + 1e-9) / (P[1][k, u:w].sum() + 1e-9)))
    return float((np.array(o) > 0).mean()), float(np.median(o))


def drift(G, O):
    """median |beat error| per 4 s of beats G against beats O (nearest)"""
    r = []
    for s in (14, 18, 22, 26): o = O[(O >= s) & (O < s + 4)]; r.append(float(np.median([np.abs(G - x).min() for x in o])) if len(o) and len(G) else np.nan)
    return r


def prepare():
    from beat_this.inference import Audio2Beats
    BT = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; W = []
    for q in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = q.name; d = OUT8 / i; d.mkdir(parents=True, exist_ok=True); V = json.loads((q / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; pre_d, post_d = DL.separate(org, OUTL / i)
        Bo = BT(org, SR)[0]; g, s = song_grid(Bo); N = snap_notes(IDX[i], v, V["key"], g); bd, info = band8(org, pre_d, post_d, g, N); m = blank(org)
        if bd is None: print("NO BAND", i, info); continue
        m[a:b] = bd; Bb = song_grid(BT(m, SR)[0])[0]; gg = np.interp(np.arange(0, len(g) - .5, .5), np.arange(len(g)), g); e = [drift(gg, Bo), drift(np.interp(np.arange(0, len(Bb) - .5, .5), np.arange(len(Bb)), Bb), g)]
        W.append(dict(id=i, d=d, key=V["key"], org=org, bd=bd, N=N, g=g, e=e, shift=v["shift"])); print(f"plan {i[:30]:31s} grid score {s:.2f} | song beats->grid", " ".join(f"{x:.3f}" for x in e[0]), "| grid->band beats", " ".join(f"{x:.3f}" for x in e[1]), info, len(N), flush=True)
    for j, n in enumerate(("song beats vs grid", "grid vs beats of new band")): E = np.array([w["e"][j] for w in W]); print("RESULT", n, "mean per quarter", np.nanmean(E, 0).round(3), "worst song", np.nanmax(E, 0).round(3), flush=True)
    return W, BT, IDX


if __name__ == "__main__":
    W, BT, IDX = prepare()
    if "plan" in sys.argv: sys.exit()
    import diag_lag
    todo = [(w, k, s) for w in W for k in SEEDS for s in SEEDS[k] if not (w["d"] / f"lead_{k}_{s}.flac").exists()]
    if todo:
        G = Lead()
        for w, k, s in todo: sf.write(w["d"] / f"lead_{k}_{s}.flac", G(w["N"], K.DST / "items" / w["id"] / "backing.flac", TXT[k], seed=s, outdir=str(w["d"])), SR); print("[gen]", w["id"], k, s, flush=True)
        del G; torch.cuda.empty_cache()
    T = Tagger(); rows = []
    for w in W:
        i, d, N, org, bd = (w[k] for k in ("id", "d", "N", "org", "bd"))
        for k in SEEDS:
            C = []
            for s in SEEDS[k]:                                                             # keep the take with clear attacks on every note, right notes, right instrument
                y = sf.read(d / f"lead_{k}_{s}.flac", dtype="float32")[0]; A_ = [x[2] for x in diag_lag.lag(y, N, mx=.03)]; m = measure(y.mean(1), dict(ref_notes=N, ctx_key=w["key"])); tg = T(y); top = [T.L[j] for j in np.argsort(-tg) if T.L[j] not in ("Music", "Musical instrument")][:2]; h = any(x in INST[k][1] for x in top); C.append((np.mean(A_) + min(A_) + m["mel"] + .4 * h, s, h, y))
            _, s, h, y = max(C, key=lambda z: z[0]); out, z, B_ = mix(org, bd, y, N); sf.write(d / f"v8_{k}.mp3", out, SR); old = assemble(org, bd, y, N); au = audible(z, B_, N); m = measure(out.mean(1), dict(ref_notes=N, ctx_key=w["key"])); Bx = song_grid(BT(out, SR)[0])[0]
            o7 = sf.read(OUT7 / i / f"v7_{k}.mp3", dtype="float32")[0]; B7 = song_grid(BT(o7, SR)[0])[0]; hf = lambda G: np.interp(np.arange(0, len(G) - .5, .5), np.arange(len(G)), G)
            rows.append(dict(id=i, ver=k, seed=s, heard=h, audible=au[0], margin=au[1], mel=m["mel"], mel_tol=m["mel_tol"], level_db=m["level_db"], drift8=drift(hf(Bx), w["g"]), drift7=drift(hf(B7), w["g"]), steady=None)); print("[mix]", i, k, s, h, f"audible {au[0]:.2f} {au[1]:+.1f} dB mel {m['mel_tol']:.2f}", flush=True)
    (OUT8 / "metrics.json").write_text(json.dumps(rows))
    for k in SEEDS:
        r = [x for x in rows if x["ver"] == k]; print(f"RESULT {k}: heard right {sum(x['heard'] for x in r)}/{len(r)} audible notes {np.mean([x['audible'] for x in r]):.2f} (worst {min(x['audible'] for x in r):.2f}) margin {np.mean([x['margin'] for x in r]):+.1f} mel_tol {np.mean([x['mel_tol'] for x in r]):.2f} level {np.mean([x['level_db'] for x in r]):+.1f}")
        for v in ("drift7", "drift8"): E = np.array([x[v] for x in r]); print("   ", v, "per quarter", np.nanmean(E, 0).round(3), "worst", np.nanmax(E, 0).round(3), "songs with any quarter >50 ms:", int((np.nanmax(E, 1) > .05).sum()))
    print("DONE")
