"""Pilot 2: hum -> notes baseline, with and without a text prompt.
Inputs : midi_key, hum_key (from pilot 1), note_key (CREPE -> notes -> resynth, key shift
         estimated from the hum), note_okey (same notes, oracle key shift from label MIDI).
Prompts: none / text. Same songs, gap, seed as pilot 1. Resumable.
Prompts are written from the example file names only (instrument/genre), not from listening.
"""
import sys
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
from pilot_hum_vs_midi import *
from scipy.ndimage import median_filter

INPUTS = ["midi_key", "hum_key", "note_key", "note_okey"]
PROMPTS = {
    "322_piano": "A solo piano performance with a clear melody, supported by left-hand chords and bass notes.",
    "49_piano": "A solo piano performance with a clear melody, supported by left-hand chords and bass notes.",
    "785_piano": "A solo piano performance with a clear melody, supported by left-hand chords and bass notes.",
    "57_jazz": "An instrumental jazz ensemble with a lead melody, accompanied by piano chords, double bass and drums.",
    "610_bass": "An instrumental piece with a lead melody, accompanied by chords and a warm, prominent bass line.",
    "703_mideast": "A Middle Eastern instrumental with a lead melody, accompanied by plucked strings, bass and hand percussion.",
    "933_string": "A string ensemble with a violin melody, accompanied by violas, cellos and double bass harmonies.",
}
MAJ, MIN = [0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]


def gen_path(d, c, p):
    return d / (f"gen_{c}.wav" if p == "none" else f"gen_{c}_text.wav")


def hum_to_notes(hk):
    """(start, end, midi) list on a 0..1 time axis over the hum's voiced span, hum's own key."""
    import torchcrepe
    y = librosa.load(ROOT / f"data/humtrans/wav/{hk}.wav", sr=16000)[0]
    f0, per = torchcrepe.predict(torch.tensor(y)[None], 16000, hop_length=160, fmin=50, fmax=1000, model="full",
                                 return_periodicity=True, batch_size=1024, device="cuda")
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    v = per > 0.5; vi = np.flatnonzero(v); sl = slice(vi[0], vi[-1] + 1)
    x, v = librosa.hz_to_midi(f0[sl]), v[sl]
    tune = np.angle(np.exp(2j * np.pi * x[v]).mean()) / (2 * np.pi)      # global tuning offset
    q = np.where(v, np.round(median_filter(x - tune, 15)), -1).astype(int)
    edges = np.flatnonzero(np.diff(q)) + 1
    runs = [[a, b, q[a]] for a, b in zip(np.r_[0, edges], np.r_[edges, len(q)])]
    out = []
    for r in runs:                                                       # absorb <80 ms blips
        if out and (r[1] - r[0] < 8 or r[2] == out[-1][2]): out[-1][1] = r[1]
        else: out.append(r)
    return [(a / len(q), b / len(q), int(p)) for a, b, p in out if p >= 0]


def prepare2(items):
    n = int(TOTAL * SR)
    for m in items:
        d = OUT / f"item{m['item']:02d}"
        if (d / "cond_note_okey.wav").exists(): continue
        notes = hum_to_notes(m["hum"])
        for c, s in (("note_key", m["hum_shift"]), ("note_okey", m["midi_shift"])):
            y = synth([(START + a * GAP, START + b * GAP, p + s + m["hum_oct"]) for a, b, p in notes], n)
            y /= np.abs(y).max() / 0.5
            sf.write(d / f"cond_{c}.wav", np.stack([y, y], 1), SR)
        print(f"[prep {m['item']}] {len(notes)} notes from hum, label has {len(m['ref_notes'])}", flush=True)


def canon(m, c):
    """Same key shift -> identical input, so reuse instead of regenerating."""
    return "note_key" if c == "note_okey" and m["shift_agree"] else c


def generate2(items):
    todo = [(m, c, p) for m in items for p in ("none", "text") for c in INPUTS
            if canon(m, c) == c and not gen_path(OUT / f"item{m['item']:02d}", c, p).exists()]
    print(f"{len(todo)} clips to generate", flush=True)
    if not todo: return
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    import MuseControlLite_setup as S
    from config_inference import get_config
    cfg = get_config()
    cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START,
                "audio_mask_end_seconds": END, "show_result_and_plt": False})
    ex, ck = S.initialize_condition_extractors(cfg)
    pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    orig = S.compute_melody_v2
    with torch.no_grad():
        for m, c, p in todo:
            d = OUT / f"item{m['item']:02d}"; t = time.time()
            S.compute_melody_v2 = lambda _p, mp=str(d / f"cond_{c}.wav"): orig(mp)
            cond, ca = S.process_musical_conditions(cfg, m["song"], ex, str(d), m["item"], torch.float16, pipe)
            w = pipe(extracted_condition=cond, extracted_condition_audio=ca,
                     prompt="" if p == "none" else PROMPTS[Path(m["song"]).stem], negative_prompt="",
                     num_inference_steps=cfg["denoise_step"], guidance_scale_text=cfg["guidance_scale_text"],
                     guidance_scale_con=cfg["guidance_scale_con"], guidance_scale_audio=cfg["guidance_scale_audio"],
                     num_waveforms_per_prompt=1, audio_end_in_s=TOTAL,
                     generator=torch.Generator().manual_seed(42)).audios
            tmp = d / "tmp.wav"; sf.write(tmp, w[0].T.float().cpu().numpy(), SR); tmp.rename(gen_path(d, c, p))
            print(f"[gen {m['item']} {c} {p}] {time.time() - t:.1f}s", flush=True)
    os.chdir(cwd); del pipe; torch.cuda.empty_cache()


def measure(y, m):
    """Metrics on the gap of a full-length mono signal."""
    from utils.extract_conditions import extract_melody_one_hot
    a, b = int(START * SR), int(END * SR)
    seg, ctx = y[a:b], np.concatenate([y[:a], y[b:]])
    tmp = OUT / "tmp_seg.wav"; sf.write(tmp, seg, SR)
    oh = extract_melody_one_hot(str(tmp)); ref = np.full(oh.shape[1], -1)
    for s, e, p in m["ref_notes"]:
        ref[int((s - START) * SR / HOP): int((e - START) * SR / HOP)] = int(p) % 12
    on = ref >= 0; tol = maximum_filter1d(oh, size=2 * int(0.1 * SR / HOP) + 1, axis=1)
    P = np.abs(librosa.stft(seg, n_fft=8192, hop_length=2048)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=8192)
    ch = librosa.feature.chroma_cqt(y=seg, sr=SR, hop_length=1024, norm=None).sum(1)
    scale = [(int(m["ctx_key"][0]) + k) % 12 for k in (MAJ if m["ctx_key"][1] == "major" else MIN)]
    prof = lambda z: 10 * np.log10(librosa.feature.melspectrogram(y=z, sr=SR, n_mels=64).mean(1) + 1e-8)
    ps, pc = prof(seg), prof(ctx)
    return dict(mel=float(oh[ref[on], np.flatnonzero(on)].mean()), mel_tol=float(tol[ref[on], np.flatnonzero(on)].mean()),
                bass=float(P[f < 200].sum() / P.sum()), in_scale=float(ch[scale].sum() / ch.sum()),
                timbre_db=float(np.abs((ps - ps.mean()) - (pc - pc.mean())).mean()),
                level_db=float(20 * np.log10((seg.std() + 1e-9) / (ctx.std() + 1e-9))))


def evaluate2(items):
    sys.path.insert(0, REPO)
    L = lambda p: librosa.load(p, sr=SR, mono=True)[0]
    rows = []
    for m in items:
        d = OUT / f"item{m['item']:02d}"
        rows.append(dict(item=m["item"], cond="original", prompt="-", **measure(L(m["song"]), m)))
        for c in INPUTS:
            rows.append(dict(item=m["item"], cond=c, prompt="input", **measure(L(d / f"cond_{c}.wav"), m)))
            for p in ("none", "text"):
                rows.append(dict(item=m["item"], cond=c, prompt=p, **measure(L(gen_path(d, canon(m, c), p)), m)))
    (OUT / "results_notes_text.json").write_text(json.dumps(rows, indent=1))
    ks = ["mel", "mel_tol", "bass", "in_scale", "timbre_db", "level_db"]
    print("\nRESULT " + " " * 10 + "".join(f"{k:>15s}" for k in ks))
    for p in ("-", "input", "none", "text"):
        for c in ["original"] + INPUTS:
            r = [x for x in rows if x["cond"] == c and x["prompt"] == p]
            if r: print(f"{c:10s}{p:6s} " + "".join(f"{np.mean([x[k] for x in r]):9.3f}±{np.std([x[k] for x in r]):.2f}" for k in ks))


if __name__ == "__main__":
    items = prepare()
    prepare2(items); generate2(items); evaluate2(items)
    print("DONE")
