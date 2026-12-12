"""Can MuseControlLite's rhythm/dynamics control bring the drums back? 5 drum-heavy MUSDB dev songs, true key.
pseudo-song = backing with the gap filled by looping whole bars from just before it (context only);
rhythm and dynamics curves are measured on the pseudo-song.
stereo adapter : st_bass (current) | st_text (+ drum prompt) | st_none (no melody) | st_own (song's own pitches, control)
musical adapter: mu_rdm (rhythm+dynamics+melody/bass) | mu_rm (no dynamics) | mu_rd (no melody) | mu_rdm_text | mu_oracle (curves of the uncut song, control)"""
from demo20 import *
OUTD = ROOT / "outputs/drums5"; N5 = 5; TEXT = "Steady drum groove with kick, snare and hi-hat, full band backing track."
ST = ["st_text", "st_none", "st_own"]; MU = ["mu_rdm", "mu_rm", "mu_rd", "mu_rdm_text", "mu_oracle"]


def pseudo(org, c):
    B = np.array(c["beats"]); D_ = np.array(c["downbeats"]); pre, post = B[B < START], B[B >= END]
    per = float(np.median(np.diff(pre))); k = max(1, round((post[0] - pre[-1]) / per)); per = (post[0] - pre[-1]) / k
    d = D_[D_ < START]; bpb = int(np.clip(np.median(np.round(np.diff(d) / per)), 2, 6)) if len(d) > 2 else 4
    bars = max(1, min(4, int((START - .2) / (bpb * per)))); L = int(round(bars * bpb * per * SR)); y = org.copy(); a, b = int(START * SR), int(END * SR)
    f = SR // 100; r = np.linspace(0, 1, f)[:, None]
    for s in range(a, b, L):
        e = min(b, s + L); y[s:e] = y[s - L:e - L] if s == a else y[a:a + e - s]
    return y, dict(period=per, bpb=bpb, bars=bars)


def grid(notes, chords):
    g = np.zeros((128, 4097), np.float32); s = lay(notes, chords, "bass")
    for ch in s:
        ok = ch < 100; g[ch[ok] - 1, np.flatnonzero(ok)] = 1                # silent filler slots (125-128) stay empty
    return g


def drum_metrics(y, o):
    a, b = int(START * SR), int(END * SR); P = lambda z: librosa.effects.percussive(z[a:b], margin=2); p, q = P(y), P(o)
    e = lambda z: librosa.onset.onset_strength(y=z, sr=SR, hop_length=512); u, v = e(p), e(q); lag = range(-8, 9)
    H = lambda z: (np.abs(librosa.stft(z[a:b], n_fft=2048))[librosa.fft_frequencies(sr=SR, n_fft=2048) > 5000] ** 2).sum()
    return dict(perc=float((p ** 2).sum() / (y[a:b] ** 2).sum()), perc_db=float(10 * np.log10((p ** 2).sum() / (q ** 2).sum())), hf_db=float(10 * np.log10((H(y) + 1e-9) / H(o))),
                groove=float(max(np.corrcoef(np.roll(u, l), v)[0, 1] for l in lag)))


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True); R0 = json.loads((DEMO / "metrics.json").read_text()); top = [x["id"] for x in sorted((r for r in R0 if r["ver"] == "original"), key=lambda r: -r["perc"])[:N5]]
    I = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; W = []
    for i in top:
        V = json.loads((DEMO / i / "versions.json").read_text()); v, name = next((v, k) for k, v in V["v"].items() if v["right"]); d = OUTD / i; d.mkdir(exist_ok=True)
        org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; y, info = pseudo(org, fix_beats(K.analyse(i))); sf.write(d / "pseudo.wav", y, SR); sf.write(d / "org.wav", org, SR)
        shutil.copy(DEMO / i / f"raw_{name}.flac", d / "raw_st_bass.flac"); W.append((i, d, v, V["key"], org)); print("plan", i, name, info, flush=True)
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    import MuseControlLite_setup as S
    from config_inference import get_config
    from madmom.features.downbeats import RNNDownBeatProcessor
    import gc
    om, od, rp = S.compute_melody_v2, S.compute_dynamics, RNNDownBeatProcessor(); cur = {}
    S.compute_melody_v2 = lambda p: cur["slots"]; S.compute_melody = lambda p: cur["grid"]; S.compute_dynamics = lambda p: cur["dyn"]; S.RNNDownBeatProcessor = lambda: (lambda p: cur["rhy"])
    for fam, names in (("st", ST), ("mu", MU)):
        if all((d / f"raw_{n}.flac").exists() for _, d, *_ in W for n in names): continue
        cfg = get_config(); types = ["melody_stereo", "audio"] if fam == "st" else ["dynamics", "rhythm", "melody_mono", "audio"]
        cfg.update({"condition_type": types, "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
        ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda"); pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            for i, d, v, _, org in W:
                for n in names:
                    if (d / f"raw_{n}.flac").exists(): continue
                    cur["slots"] = om(str(d / "org.wav")) if n == "st_own" else lay(v["notes"], v["chords"], "bass"); cur["grid"] = grid(v["notes"], v["chords"])
                    if fam == "mu": src = str(d / ("org.wav" if n == "mu_oracle" else "pseudo.wav")); cur["dyn"], cur["rhy"] = od(src), rp(src)
                    t = [x for x in types if not (n == "mu_rm" and x == "dynamics") and not (n == "mu_rd" and x == "melody_mono")]
                    cond, ca = S.process_musical_conditions(dict(cfg, condition_type=t), str(K.DST / "items" / i / "backing.flac"), ex, str(d), 0, torch.float16, pipe)
                    if n == "st_none": cond = cond * 0
                    w = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt=TEXT if "text" in n else "", negative_prompt="", num_inference_steps=cfg["denoise_step"], guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                             guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
                    sf.write(d / "tmp.flac", np.clip(w[0].T.float().cpu().numpy(), -1, 1), SR); (d / "tmp.flac").rename(d / f"raw_{n}.flac"); print("[gen]", i, n, flush=True)
        del pipe, ex; gc.collect(); torch.cuda.empty_cache()
    os.chdir(cwd); rows = []
    for i, d, v, ck, org in W:
        for n in ["original", "loop", "st_bass", *ST, *MU]:
            y = org if n == "original" else sf.read(d / "pseudo.wav", dtype="float32")[0] if n == "loop" else paste(sf.read(d / f"raw_{n}.flac", dtype="float32")[0], org)
            if n not in ("original",): sf.write(d / f"{n}.mp3", np.clip(y, -1, 1), SR)
            z = y.mean(1); q = measure(z, dict(ref_notes=v["notes"], ctx_key=ck)); rows.append(dict(id=i, ver=n, mel=q["mel"], bass=q["bass"], timbre_db=q["timbre_db"], **drum_metrics(z, org.mean(1))))
    (OUTD / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "bass", "perc", "perc_db", "hf_db", "groove", "timbre_db"]; print("\nRESULT      " + "".join(f"{k:>10s}" for k in ks) + "   perc per song")
    for n in dict.fromkeys(r["ver"] for r in rows):
        r = [x for x in rows if x["ver"] == n]; print(f"{n:12s}" + "".join(f"{np.mean([x[k] for x in r]):10.3f}" for k in ks) + "   " + str([round(x["perc"], 3) for x in r]))
    print("DONE")
