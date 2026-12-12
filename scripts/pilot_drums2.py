"""Follow-up: leave a trace of the looped context's drums in the melody input itself.
perc: top CQT bins of the PERCUSSIVE part of the pseudo-song, only at hit frames (no harmony clash)
loop: top CQT bins of the full pseudo-song at every frame (may clash with the new melody)
st_*: stereo adapter slots; mu_*: rhythm (no dynamics) + grid. Same 5 songs / seed as pilot_drums.py."""
from pilot_drums import *
NEW_ST, NEW_MU = ["st_perc", "st_loop"], ["mu_perc", "mu_loop"]


def traces(d):
    """top-4 bins (1-based, 4 x 4097) of percussive / full pseudo-song and the hit mask"""
    sys.path.insert(0, REPO); from utils.extract_conditions import compute_melody_v2
    y = sf.read(d / "pseudo.wav", dtype="float32")[0].T; p = np.stack([librosa.effects.percussive(c, margin=2) for c in y]); sf.write(d / "t.wav", p.T, SR)
    P, F = compute_melody_v2(str(d / "t.wav"))[0::2], compute_melody_v2(str(d / "pseudo.wav"))[0::2]; (d / "t.wav").unlink()
    r = librosa.feature.rms(y=p.mean(0), frame_length=1024, hop_length=512)[0][:4097]; r = np.pad(r, (0, 4097 - len(r)))
    g = r[int(START * SR / 512):int(END * SR / 512)]; return P, F, r > .25 * np.percentile(g, 98)


def mix_slots(v, T, kind):
    P, F, hit = T; s = lay(v["notes"], v["chords"], "bass"); mel = np.zeros(4097, bool)
    for a, b, _ in v["notes"]: mel[int(round(a * SR / 512)):int(round(b * SR / 512))] = True
    src, on = (P, hit) if kind == "perc" else (F, np.ones(4097, bool)); o = s.copy()
    # slots are L1 R1 L2 R2 ...; base order = mel, mel+1, mel-1, bass
    for side in (0, 1):
        m, n = on & mel, on & ~mel
        o[side + 2, m], o[side + 4, m] = s[side + 6, m], src[0, m]; o[side + 6, m] = src[1, m]          # mel, bass, trace, trace
        for k in range(4): o[side + 2 * k, n] = src[k, n]
    return o


def mix_grid(v, T, kind):
    P, F, hit = T; g = grid(v["notes"], v["chords"]); src, on = (P, hit) if kind == "perc" else (F, np.ones(4097, bool)); j = np.flatnonzero(on)
    for k in range(4): g[src[k, j] - 1, j] = 1
    return g


if __name__ == "__main__":
    I0 = json.loads((OUTD / "metrics.json").read_text()); ids = list(dict.fromkeys(r["id"] for r in I0)); W = []
    for i in ids:
        V = json.loads((DEMO / i / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); d = OUTD / i
        W.append((i, d, v, V["key"], sf.read(d / "org.wav", dtype="float32")[0], traces(d))); print("hit share", i, round(float(W[-1][5][2].mean()), 2), flush=True)
    cwd = os.getcwd(); os.chdir(REPO); import MuseControlLite_setup as S; from config_inference import get_config; from madmom.features.downbeats import RNNDownBeatProcessor; import gc
    rp = RNNDownBeatProcessor(); cur = {}; S.compute_melody_v2 = lambda p: cur["m"]; S.compute_melody = lambda p: cur["m"]; S.RNNDownBeatProcessor = lambda: (lambda p: cur["rhy"])
    for names, types in ((NEW_ST, ["melody_stereo", "audio"]), (NEW_MU, ["rhythm", "melody_mono", "audio"])):
        cfg = get_config(); cfg.update({"condition_type": types, "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
        ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda"); pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            for i, d, v, _, _, T in W:
                for n in names:
                    if (d / f"raw_{n}.flac").exists(): continue
                    k = n[3:]; cur["m"] = mix_slots(v, T, k) if n[:2] == "st" else mix_grid(v, T, k)
                    if n[:2] == "mu": cur["rhy"] = rp(str(d / "pseudo.wav"))
                    cond, ca = S.process_musical_conditions(cfg, str(K.DST / "items" / i / "backing.flac"), ex, str(d), 0, torch.float16, pipe)
                    w = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="", num_inference_steps=50, guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                             guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
                    sf.write(d / "tmp.flac", np.clip(w[0].T.float().cpu().numpy(), -1, 1), SR); (d / "tmp.flac").rename(d / f"raw_{n}.flac"); print("[gen]", i, n, flush=True)
        del pipe, ex; gc.collect(); torch.cuda.empty_cache()
    os.chdir(cwd); rows = [r for r in I0 if r["ver"] not in NEW_ST + NEW_MU]
    for i, d, v, ck, org, _ in W:
        for n in NEW_ST + NEW_MU:
            y = paste(sf.read(d / f"raw_{n}.flac", dtype="float32")[0], org); sf.write(d / f"{n}.mp3", np.clip(y, -1, 1), SR); z = y.mean(1)
            q = measure(z, dict(ref_notes=v["notes"], ctx_key=ck)); rows.append(dict(id=i, ver=n, mel=q["mel"], bass=q["bass"], timbre_db=q["timbre_db"], **drum_metrics(z, org.mean(1))))
    (OUTD / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "bass", "perc", "perc_db", "hf_db", "groove", "timbre_db"]; print("\nRESULT      " + "".join(f"{k:>10s}" for k in ks) + "   perc per song")
    for n in ["original", "st_bass", "mu_rm", "mu_rdm", *NEW_ST, *NEW_MU]:
        r = [x for x in rows if x["ver"] == n]; print(f"{n:12s}" + "".join(f"{np.mean([x[k] for x in r]):10.3f}" for k in ks) + "   " + str([round(x["perc"], 3) for x in r]))
    print("DONE")
