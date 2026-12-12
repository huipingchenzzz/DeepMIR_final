"""Lead line as its own layer: melody control + instrument prompt, no surrounding audio, so the band does not decide the timbre.
Run directly: timbre test, 5 songs x 5 instruments, with and without the surrounding audio."""
from pilot_layer import *
INST = {"piano": ("Solo piano playing a clear lead melody, clean studio recording, no other instruments.", ["Piano", "Electric piano", "Keyboard (musical)"]),
        "violin": ("Solo violin playing an expressive legato lead melody, clean studio recording, no other instruments.", ["Violin, fiddle", "Bowed string instrument", "String section", "Cello"]),
        "flute": ("Solo flute playing a gentle lead melody, clean studio recording, no other instruments.", ["Flute", "Wind instrument, woodwind instrument"]),
        "sax": ("Solo saxophone playing a smooth lead melody, clean studio recording, no other instruments.", ["Saxophone", "Wind instrument, woodwind instrument"]),
        "acoustic_guitar": ("Solo nylon string acoustic guitar playing a clear fingerpicked lead melody, clean studio recording.", ["Acoustic guitar", "Plucked string instrument"])}


class Lead:
    def __init__(s):
        s.cwd = os.getcwd(); os.chdir(REPO); import MuseControlLite_setup as S; from config_inference import get_config; s.S = S; s.cur = {}; S.compute_melody_v2 = lambda p: s.cur["m"]
        s.cfg = get_config(); s.cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
        s.ex, ck = S.initialize_condition_extractors(s.cfg); s.pipe = S.setup_MuseControlLite(s.cfg, torch.float16, ck).to("cuda"); s.pipe.set_progress_bar_config(disable=True); os.chdir(s.cwd)

    @torch.no_grad()
    def __call__(s, notes, backing, prompt, ctx=False, seed=42, con=None, outdir="/tmp", free=False):
        fr = lambda t: int(round(t * SR / 512)); g = np.repeat(np.array([128, 127, 126, 125]), 2)[:, None] * np.ones((1, 4097), int)
        for x, y, p in notes: g[:, fr(x):fr(y)] = np.repeat(np.array([p + 1, p + 2, p, p + 13]), 2)[:, None]       # what a plain tone looks like
        s.cur["m"] = g.astype(np.int32); os.chdir(REPO); cond, ca = s.S.process_musical_conditions(s.cfg, str(backing), s.ex, outdir, 0, torch.float16, s.pipe); os.chdir(s.cwd)
        if free: cond = cond * 0                                                            # no melody control at all (as opposed to 'nothing sounds here')
        z = s.pipe(extracted_condition=cond, extracted_condition_audio=ca if ctx else ca * 0, prompt=prompt, negative_prompt="", num_inference_steps=50, guidance_scale_text=s.cfg["guidance_scale_text"], guidance_scale_con=con or s.cfg["guidance_scale_con"],
                   guidance_scale_audio=s.cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(seed)).audios
        return np.clip(z[0].T.float().cpu().numpy(), -1, 1)


class Tagger:
    def __init__(s):
        from transformers import ASTForAudioClassification, AutoFeatureExtractor
        n = "MIT/ast-finetuned-audioset-10-10-0.4593"; s.fx = AutoFeatureExtractor.from_pretrained(n); s.m = ASTForAudioClassification.from_pretrained(n).eval().cuda(); s.L = s.m.config.id2label
    @torch.no_grad()
    def __call__(s, y):
        z = librosa.resample(y[a:b].mean(1), orig_sr=SR, target_sr=16000); z = z / (np.abs(z).max() + 1e-9) * .7
        return torch.stack([s.m(**s.fx(z[k:k + 160000], sampling_rate=16000, return_tensors="pt").to("cuda")).logits[0] for k in (0, 96000)]).mean(0).sigmoid().cpu().numpy()


if __name__ == "__main__":
    D = ROOT / "outputs/lead5"; D.mkdir(exist_ok=True, parents=True); G = Lead(); J = []
    for i in FIVE:
        V = json.loads((DEMO / i / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"])
        for k, (txt, _) in INST.items():
            for ctx in ((False, True) if k in ("piano", "violin") else (False,)):
                f = D / f"{i}__{k}{'_ctx' if ctx else ''}.flac"
                if not f.exists(): sf.write(f, G(v["notes"], K.DST / "items" / i / "backing.flac", txt, ctx, outdir=str(D)), SR)
                J.append((i, k, ctx, f, v, V["key"])); print("[gen]", f.name, flush=True)
    del G; torch.cuda.empty_cache(); T = Tagger(); GT = [j for j, l in T.L.items() if l in ("Electric guitar", "Distortion", "Rock music", "Guitar")]; R = {}
    for i, k, ctx, f, v, ck in J:
        y = sf.read(f, dtype="float32")[0]; p = T(y); top = [T.L[j] for j in np.argsort(-p) if T.L[j] not in ("Music", "Musical instrument")][:2]; q = measure(y.mean(1), dict(ref_notes=v["notes"], ctx_key=ck))
        R.setdefault((k, ctx), []).append((any(t in INST[k][1] for t in top), q["mel"], float(p[GT].max()), top[0]))
    print("\nRESULT instrument  context   heard as intended (top-2)   melody   guitar/rock prob   top tags")
    for (k, c), r in R.items(): print(f"{k:16s}{'yes' if c else 'no':8s}{sum(x[0] for x in r)}/5   {np.mean([x[1] for x in r]):.3f}   {np.mean([x[2] for x in r]):.2f}   {[x[3] for x in r]}")
    print("DONE")
