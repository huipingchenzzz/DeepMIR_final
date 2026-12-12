"""Version 5: generated melody + bass that plays on the kick hits, plus the song's own drums continued through the gap.
Compared on the 20 demo songs with st_bass+drums (held bass) and the earlier versions. True key, seed 42."""
from pilot_layer import *
import drum_loop as LP
OUT5 = ROOT / "outputs/v5"


def hits(dr, beats):
    """kick onset times in the gap (from the continued drums); beats if there is hardly any kick"""
    e = LP.bands(dr[a:b])[0]; th = max(.35 * np.percentile(e, 99), 1e-3); k = np.flatnonzero((e[1:-1] >= e[:-2]) & (e[1:-1] > e[2:]) & (e[1:-1] > th)) + 1; t = []
    for x in k / LP.FS + START:
        if not t or x - t[-1] > .16: t.append(float(x))
    if len(t) < 12: B = np.array(beats); per = float(np.median(np.diff(B[B < START]))); t = list(np.arange(B[B < START][-1] + per, END, per)); t = [x for x in t if x >= START]
    return t


def lay_rhythm(v, T):
    s = lay(v["notes"], v["chords"], "bass"); fr = lambda t: int(round(t * SR / 512)); on = np.zeros(4097, bool)
    for x, y in zip(T, T[1:] + [END]): on[fr(x):fr(max(x + .1, min(y - .07, x + .7)))] = True
    mel = np.zeros(4097, bool)
    for p, q, _ in v["notes"]: mel[fr(p):fr(q)] = True
    off = ~on & mel
    for side in (0, 1): s[side + 6, off] = np.minimum(s[side, off] + 12, 124)     # bass slot rests -> octave of the melody, as a plain tone would give
    r = ~on & ~mel; s[:, r] = np.repeat(np.array([128, 127, 126, 125]), 2)[:, None]  # nothing sounding
    return s


def sync(y, dr):
    """does the low end of the generated layer move with the kick?"""
    import scipy.signal as ss
    q = ss.sosfiltfilt(ss.butter(4, [50, 250], "band", fs=SR, output="sos"), y[a:b].mean(1)); e = librosa.feature.rms(y=q, frame_length=1024, hop_length=LP.H)[0]; d = np.maximum(0, np.diff(np.log1p(100 * e), prepend=0)); d = np.convolve(d, np.hanning(17), "same")
    k = LP.bands(dr[a:b])[0]; k = np.convolve(k, np.hanning(17), "same"); n = min(len(d), len(k)); return float(max(np.corrcoef(np.roll(d, l)[:n], k[:n])[0, 1] for l in range(-12, 13)))


if __name__ == "__main__":
    OUT5.mkdir(parents=True, exist_ok=True); W = []
    for p in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = p.name; d = OUT5 / i; d.mkdir(exist_ok=True); V = json.loads((p / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]
        pre, post = DL.separate(org, OUTL / i); c = fix_beats(K.analyse(i)); dr, info = LP.continue_drums2(pre, post, K.analyse(i)["beats"]); T = hits(dr, c["beats"]); sf.write(d / "drums.flac", np.clip(dr, -1, 1), SR); W.append((i, d, v, V["key"], org, dr, T)); print("plan", i, {k: (x if k != "rms" else None) for k, x in info.items()}, len(T), "bass hits", flush=True)
    jobs = [w for w in W if not (w[1] / "raw_rb.flac").exists()]
    if jobs:
        cwd = os.getcwd(); os.chdir(REPO); import MuseControlLite_setup as S; from config_inference import get_config; cur = {}; S.compute_melody_v2 = lambda p: cur["m"]
        cfg = get_config(); cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
        ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda"); pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            for i, d, v, _, org, dr, T in jobs:
                cur["m"] = lay_rhythm(v, T); cond, ca = S.process_musical_conditions(cfg, str(K.DST / "items" / i / "backing.flac"), ex, str(d), 0, torch.float16, pipe)
                z = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="", num_inference_steps=50, guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                         guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
                sf.write(d / "tmp.flac", np.clip(z[0].T.float().cpu().numpy(), -1, 1), SR); (d / "tmp.flac").rename(d / "raw_rb.flac"); print("[gen]", i, flush=True)
        os.chdir(cwd)
    rows = []
    for i, d, v, ck, org, dr, T in W:
        old = next(x for x in (ROOT / "outputs/drums15" / i, OUTD / i) if x.exists()); fd = SR // 50; n = min(len(org), len(dr)); w = np.zeros(n); w[a:b] = 1; r = np.linspace(0, 1, fd); w[a:a + fd] = r; w[b - fd:b] = r[::-1]; L_ = lambda f: paste(sf.read(f, dtype="float32")[0], org)[:n]; D_ = dr[:n] * w[:, None]
        true = sf.read(ROOT.parent / "x" if 0 else Path("/media/md-531-3080/新增磁碟區/datasets/musdb18_stems/train") / next(x["song"] for x in IDX if x["id"] == i) / "drums.flac", start=next(x["t"] for x in IDX if x["id"] == i) * SR, frames=2097152, dtype="float32")[0] if (IDX := json.loads((K.DST / "index.json").read_text())["items"]) else None
        A_ = {"original": org[:n], "st_perc": L_(old / "raw_st_perc.flac"), "mu_perc": L_(old / "raw_mu_perc.flac"), "held+drums": L_(old / "raw_st_bass.flac") + D_, "v5": L_(d / "raw_rb.flac") + D_}; TB = LP.bands(true[a:b])
        for k, y in A_.items():
            pk = np.abs(y).max(); y = y * min(1, .99 / pk); 
            if k in ("v5", "held+drums"): sf.write(d / f"{k.replace('+', '_')}.mp3", y, SR)
            z = y.mean(1); q = measure(z, dict(ref_notes=v["notes"], ctx_key=ck)); src = dr if k in ("v5", "held+drums") else true; g = {"v5": L_(d / "raw_rb.flac"), "held+drums": L_(old / "raw_st_bass.flac")}.get(k, y); E = LP.bands(librosa.effects.percussive(y[a - 2048:b + 2048].T, margin=1.5).T[2048:-2048]); m = min(E.shape[1], TB.shape[1])
            rows.append(dict(id=i, ver=k, mel=q["mel"], mel_tol=q["mel_tol"], bass=q["bass"], timbre_db=q["timbre_db"], peak=float(pk), drum_match=LP.sim(E[:, :m], TB[:, :m]), bass_sync=sync(g, src), **quality(z, org[:n].mean(1))))
    (OUT5 / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "mel_tol", "bass", "perc_db", "hiss_db", "drum_dist", "drum_match", "groove", "bass_sync", "timbre_db", "peak"]
    for nm, S_ in (("five demo songs", FIVE), ("all 20", [w[0] for w in W])):
        print(f"\nRESULT {nm:16s}" + "".join(f"{k:>11s}" for k in ks))
        for n in ["original", "st_perc", "mu_perc", "held+drums", "v5"]: r = [x for x in rows if x["ver"] == n and x["id"] in S_]; print(f"{n:23s}" + "".join(f"{np.mean([x[k] for x in r]):11.3f}" for k in ks))
    G = lambda n, k: np.array([r[k] for r in rows if r["ver"] == n])
    for k in ("drum_match", "bass_sync", "drum_dist", "mel"): print("v5 vs mu_perc", k, "higher in", int((G("v5", k) > G("mu_perc", k)).sum()), "/20 | vs held", int((G("v5", k) > G("held+drums", k)).sum()))
    print("DONE")
