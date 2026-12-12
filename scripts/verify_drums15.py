"""Confirm the drum-trace variants, settings frozen, on the 15 demo songs not used to choose them."""
from pilot_drums2 import *
OUTV = ROOT / "outputs/drums15"; VER = ["st_perc", "mu_rm", "mu_perc"]
if __name__ == "__main__":
    OUTV.mkdir(parents=True, exist_ok=True); used = {p.name for p in OUTD.iterdir() if p.is_dir()}; W = []
    for p in sorted(x for x in DEMO.iterdir() if x.is_dir() and x.name not in used):
        i = p.name; V = json.loads((p / "versions.json").read_text()); name, v = next((k, x) for k, x in V["v"].items() if x["right"]); d = OUTV / i; d.mkdir(exist_ok=True)
        org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; y, info = pseudo(org, fix_beats(K.analyse(i))); sf.write(d / "pseudo.wav", y, SR); shutil.copy(p / f"raw_{name}.flac", d / "raw_st_bass.flac")
        W.append((i, d, v, V["key"], org, traces(d))); print("plan", i, info["bars"], "bars, hit share", round(float(W[-1][5][2].mean()), 2), flush=True)
    cwd = os.getcwd(); os.chdir(REPO); import MuseControlLite_setup as S; from config_inference import get_config; from madmom.features.downbeats import RNNDownBeatProcessor; import gc
    rp = RNNDownBeatProcessor(); cur = {}; S.compute_melody_v2 = lambda p: cur["m"]; S.compute_melody = lambda p: cur["m"]; S.RNNDownBeatProcessor = lambda: (lambda p: cur["rhy"])
    for names, types in ((VER[:1], ["melody_stereo", "audio"]), (VER[1:], ["rhythm", "melody_mono", "audio"])):
        if all((w[1] / f"raw_{n}.flac").exists() for w in W for n in names): continue
        cfg = get_config(); cfg.update({"condition_type": types, "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
        ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda"); pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            for i, d, v, _, _, T in W:
                for n in names:
                    if (d / f"raw_{n}.flac").exists(): continue
                    cur["m"] = mix_slots(v, T, "perc") if n == "st_perc" else mix_grid(v, T, "perc") if n == "mu_perc" else grid(v["notes"], v["chords"])
                    if n[:2] == "mu": cur["rhy"] = rp(str(d / "pseudo.wav"))
                    cond, ca = S.process_musical_conditions(cfg, str(K.DST / "items" / i / "backing.flac"), ex, str(d), 0, torch.float16, pipe)
                    w = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="", num_inference_steps=50, guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                             guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
                    sf.write(d / "tmp.flac", np.clip(w[0].T.float().cpu().numpy(), -1, 1), SR); (d / "tmp.flac").rename(d / f"raw_{n}.flac"); print("[gen]", i, n, flush=True)
        del pipe, ex; gc.collect(); torch.cuda.empty_cache()
    os.chdir(cwd); rows = []
    for i, d, v, ck, org, _ in W:
        for n in ["original", "st_bass", *VER]:
            y = org if n == "original" else paste(sf.read(d / f"raw_{n}.flac", dtype="float32")[0], org); sf.write(d / f"{n}.mp3", np.clip(y, -1, 1), SR); z = y.mean(1)
            q = measure(z, dict(ref_notes=v["notes"], ctx_key=ck)); rows.append(dict(id=i, ver=n, mel=q["mel"], mel_tol=q["mel_tol"], bass=q["bass"], timbre_db=q["timbre_db"], level_db=q["level_db"], **drum_metrics(z, org.mean(1))))
    (OUTV / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "mel_tol", "bass", "perc", "perc_db", "hf_db", "groove", "timbre_db", "level_db"]; G = lambda n, k: np.array([r[k] for r in rows if r["ver"] == n]); rng = np.random.default_rng(0)
    print("\nRESULT n=%d   " % len(W) + "".join(f"{k:>10s}" for k in ks))
    for n in ["original", "st_bass", *VER]: print(f"{n:12s}" + "".join(f"{G(n, k).mean():10.3f}" for k in ks) + f"   keep>=50% {int((G(n, 'perc') >= .5 * G('original', 'perc')).sum())}  over 2x {int((G(n, 'perc') > 2 * G('original', 'perc')).sum())}")
    for n in VER:
        for k in ("mel", "perc_db", "groove", "timbre_db"):
            x = G(n, k) - G("st_bass", k); b = [rng.choice(x, len(x)).mean() for _ in range(5000)]; print(f"{n} - st_bass {k:10s}{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]  up/down {(x > 0).sum()}/{(x < 0).sum()}")
    print("perc original", G("original", "perc").round(3).tolist()); print("perc st_perc ", G("st_perc", "perc").round(3).tolist()); print("perc mu_perc ", G("mu_perc", "perc").round(3).tolist()); print("DONE")
