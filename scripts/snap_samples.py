"""Listening samples for the snapping stages. Two kinds per song, same 24 s window (song 10-34 s):
  guide_*  original backing + the note list played by a simple tone (what is SENT to the model; isolates the snapping)
  gen_*    MuseControlLite output with melody + planned bass (bass-only slots), empty prompt, seed 42
Variants: before (simple notes, as sung), after (full snapping), true (original melody). All use the TRUE key, so only
the snapping differs. Outside the gap the original audio is pasted back (100 ms crossfades).
usage: snap_samples.py <split> <outdir> <id> [<id> ...]"""
import sys, json
import pilot_accomp as A
from pilot_accomp import *
from snap_eval_musdb import C, DST
split, out, ids = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3:]; out.mkdir(parents=True, exist_ok=True)
Z = json.loads((ROOT / f"outputs/snap_musdb_{split}.json").read_text()); Rw = {r["id"]: r for r in Z["rows"]}; W = {"before": "key_true", "after": "beat_truekey", "true": "original"}
a, b = int(10 * SR), int(34 * SR); n = int(TOTAL * SR); items = []
fade = lambda y: y * np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / (.03 * SR))[:, None]
def save(name, y): sf.write(out / name, fade(y[a:b] if len(y) > b else y), SR)
for j, i in enumerate(ids):
    r = Rw[i]; p = DST / "items" / i; d = out / "_work" / i; d.mkdir(parents=True, exist_ok=True)
    back = sf.read(p / "backing.flac", dtype="float32", always_2d=True)[0][:n]; g = .08 / np.sqrt((back ** 2).mean()); back = back * g
    ctx = json.loads((C / "musdb" / f"{i}.ctx.json").read_text()); save(f"{i}__1_backing.wav", back)
    h = sf.read(p / "hum.flac", dtype="float32")[0]; h = h * (.08 / np.sqrt((h ** 2).mean())); h = h * min(1, .95 / np.abs(h).max()); sf.write(out / f"{i}__2_hum.wav", np.stack([h, h], 1), SR)
    for k, s in W.items():
        N = [(x, min(y, END), q) for x, y, q in r["notes"][s] if y > START and x < END]; N = [(max(x, START), y, q) for x, y, q in N]
        o = octave_shift(np.median([q for *_, q in N])); N = [(x, y, q + o) for x, y, q in N]; kp = r["info"]["kp"]
        ch, _ = plan(ctx, (kp[0], "minor" if kp[1] else "major"), N); np.save(d / f"slots_{k}.npy", slots(N, ch, "bass"))
        t = synth(N, n); t *= .07 / np.sqrt((t[int(START * SR):int(END * SR)] ** 2).mean()); y = back * .6 + t[:len(back), None]; save(f"{i}__guide_{k}.wav", y * min(1, .95 / np.abs(y).max()))
    items.append(dict(item=j, dir=d, song=str(p / "backing.flac"), id=i, g=g))
todo = [(m, k) for m in items for k in W if not (m["dir"] / f"gen_{k}.wav").exists()]; print(len(todo), "to generate", flush=True)
if todo:
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    import MuseControlLite_setup as S
    from config_inference import get_config
    cfg = get_config(); cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
    ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda"); pipe.set_progress_bar_config(disable=True)
    with torch.no_grad():
        for m, k in todo:
            arr = np.load(m["dir"] / f"slots_{k}.npy"); S.compute_melody_v2 = lambda _p, q=arr: q; t = time.time()
            cond, ca = S.process_musical_conditions(cfg, m["song"], ex, str(m["dir"]), m["item"], torch.float16, pipe)
            w = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="", num_inference_steps=cfg["denoise_step"], guidance_scale_text=cfg["guidance_scale_text"],
                     guidance_scale_con=cfg["guidance_scale_con"], guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
            sf.write(m["dir"] / f"gen_{k}.wav", w[0].T.float().cpu().numpy(), SR); print(m["id"], k, f"{time.time() - t:.0f}s", flush=True)
    os.chdir(cwd)
sys.path.insert(0, REPO); import pilot_notes_text as PN
PN.OUT = out / "_work"                                    # own temp file, other jobs use the default one
res = {}
for m in items:
    for k in W:
        y = sf.read(m["dir"] / f"gen_{k}.wav", dtype="float32", always_2d=True)[0]; org = sf.read(DST / "items" / m["id"] / "backing.flac", dtype="float32", always_2d=True)[0][:n] * m["g"]; q = min(len(y), len(org)); y, org = y[:q], org[:q]
        v = np.r_[int(6 * SR):int(START * SR), int(END * SR):int(38 * SR)]; y = y * (org[v].std() / y[v].std()); t = np.arange(q) / SR; e = np.clip(np.minimum((t - START) / .1 + .5, (END - t) / .1 + .5), 0, 1)[:, None]; z = y * e + org * (1 - e); save(f"{m['id']}__gen_{k}.wav", z * min(1, .95 / np.abs(z).max()))
        kp = Rw[m["id"]]["info"]["kp"]; mm = PN.measure(y.mean(1), dict(ref_notes=Rw[m["id"]]["notes"]["original"], ctx_key=(kp[0], "minor" if kp[1] else "major"))); res.setdefault(m["id"], {})[k] = {q: float(v) for q, v in mm.items()}
(out / "gen_scores.json").write_text(json.dumps(res, indent=1)); print("DONE")
