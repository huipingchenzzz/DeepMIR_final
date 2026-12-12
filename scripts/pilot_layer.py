"""Own-drums layer vs the previous versions. layer on all 20 demo songs (no new generation);
refine1/refine3/acond (the model re-renders melody + drums together) on the 5 songs of demo.html."""
import re
from pilot_drums2 import *
import drum_layer as DL; sys.path.insert(0, REPO)
OUTL = ROOT / "outputs/layer20"; FIVE = ["alexander_ross_goodbye_bolero__248", "faces_on_film_waiting_for_ga__170", "actions_one_minute_smile__107", "leaf_wicked__137", "drumtracks_ghost_bitch__282"]; GEN = ["refine1", "refine3", "acond"]
a, b = int(START * SR), int(END * SR)


def quality(y, org):
    """vs the real gap. hiss: quiet-moment level above 5 kHz; drum_dist: spectrum of percussive hits (dB, mean removed); groove: onset curve"""
    P = lambda z: librosa.effects.percussive(z[a:b], margin=2); p, q = P(y), P(org); f = librosa.fft_frequencies(sr=SR, n_fft=2048) > 5000
    h = lambda z: 10 * np.log10(np.percentile((np.abs(librosa.stft(z[a:b], n_fft=2048)) ** 2)[f].mean(0), 20) + 1e-9)
    def prof(z):
        S = librosa.feature.melspectrogram(y=z, sr=SR, n_mels=40); e = S.sum(0); x = 10 * np.log10(S[:, e >= np.percentile(e, 85)].mean(1) + 1e-9); return x - x.mean()
    return dict(hiss_db=float(h(y) - h(org)), drum_dist=float(np.abs(prof(p) - prof(q)).mean()), **drum_metrics(y, org))


if __name__ == "__main__":
    OUTL.mkdir(parents=True, exist_ok=True); W = []
    for p in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = p.name; d = OUTL / i; d.mkdir(exist_ok=True); old = next(x for x in (ROOT / "outputs/drums15" / i, OUTD / i) if x.exists()); V = json.loads((p / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"])
        org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; pre, post = DL.separate(org, d); c = fix_beats(K.analyse(i)); dr, info = DL.continue_drums(pre, post, c["beats"], c["downbeats"])
        if dr is None: print("NO DRUM GRID", i); continue
        n = min(len(org), len(dr)); g = paste(sf.read(old / "raw_st_bass.flac", dtype="float32")[0], org)[:n]; fd = SR // 10; w = np.zeros(n); w[a:b] = 1; r = np.linspace(0, 1, fd); w[a:a + fd] = r; w[b - fd:b] = r[::-1]
        mix = g + dr[:n] * w[:, None]; sf.write(d / "layer_src.wav", mix, SR); dd = org.copy(); dd[a:b] = dr[a:b]; sf.write(d / "pseudo.wav", dd, SR)
        W.append((i, d, v, V["key"], org, old)); print("plan", i, info["bars"], "bars", info["sources"].count("pre"), "pre", info["sources"].count("post"), "post, bar %.2fs" % info["bar"], flush=True)
    jobs = [(w, n) for w in W if w[0] in FIVE for n in GEN if not (w[1] / f"raw_{n}.flac").exists()]
    if jobs:
        cwd = os.getcwd(); os.chdir(REPO); import MuseControlLite_setup as S; from config_inference import get_config; cur = {}; S.compute_melody_v2 = lambda p: cur["m"]
        cfg = get_config(); cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
        ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda"); pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            for (i, d, v, _, org, _), n in jobs:
                cur["m"] = lay(v["notes"], v["chords"], "bass") if n == "acond" else mix_slots(v, traces(d), "perc")
                cond, ca = S.process_musical_conditions(cfg, str(K.DST / "items" / i / "backing.flac"), ex, str(d), 0, torch.float16, pipe); kw = {}; pipe.scheduler.config.sigma_max = {"refine1": 1., "refine3": 3.}.get(n, cfg["sigma_max"])
                wav = lambda f: torch.tensor(np.pad(sf.read(f, dtype="float32")[0], ((0, 2097152), (0, 0)))[:2097152].T[None]).to("cuda", torch.float16)
                if n == "acond":
                    e = pipe.vae.encode(wav(d / "pseudo.wav")).latent_dist.mean.repeat_interleave(12, dim=1).float().transpose(1, 2); s0, s1 = int(START / TOTAL * 1024), int(END / TOTAL * 1024); ca[-1, s0:s1] = e[0, s0:s1]
                else:  # start from the layered mix: pipeline multiplies latents by init_noise_sigma, so divide the clean part by it
                    e = pipe.vae.encode(wav(d / "layer_src.wav")).latent_dist.mean; kw = dict(latents=torch.randn(e.shape, generator=torch.Generator().manual_seed(42)).to(e) + e / pipe.scheduler.init_noise_sigma)
                z = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="", num_inference_steps=50, guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                         guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42), **kw).audios
                sf.write(d / "tmp.flac", np.clip(z[0].T.float().cpu().numpy(), -1, 1), SR); (d / "tmp.flac").rename(d / f"raw_{n}.flac"); print("[gen]", i, n, flush=True)
        os.chdir(cwd)
    rows = []
    for i, d, v, ck, org, old in W:
        for n in ["original", "st_bass", "st_perc", "mu_perc", "layer", *GEN]:
            f = {"layer": d / "layer_src.wav"}.get(n, d / f"raw_{n}.flac" if n in GEN else old / f"raw_{n}.flac")
            if n != "original" and not f.exists(): continue
            y = org if n == "original" else sf.read(f, dtype="float32")[0] if n == "layer" else paste(sf.read(f, dtype="float32")[0], org)
            if n in ("layer", *GEN): sf.write(d / f"{n}.mp3", np.clip(y, -1, 1), SR)
            z = y.mean(1); o = org.mean(1)[:len(z)]; z = z[:len(o)]; q = measure(z, dict(ref_notes=v["notes"], ctx_key=ck)); rows.append(dict(id=i, ver=n, mel=q["mel"], mel_tol=q["mel_tol"], bass=q["bass"], timbre_db=q["timbre_db"], peak=float(np.abs(y).max()), **quality(z, o)))
    (OUTL / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "mel_tol", "bass", "perc", "perc_db", "hiss_db", "drum_dist", "groove", "timbre_db"]
    for nm, S_ in (("five demo songs", FIVE), ("all 20", [w[0] for w in W])):
        print(f"\nRESULT {nm:16s}" + "".join(f"{k:>10s}" for k in ks))
        for n in ["original", "st_bass", "st_perc", "mu_perc", "layer", *GEN]:
            r = [x for x in rows if x["ver"] == n and x["id"] in S_]
            if len(r) == len(S_): print(f"{n:23s}" + "".join(f"{np.mean([x[k] for x in r]):10.3f}" for k in ks))
    print("DONE")
