"""Sanity check: stock MuseControlLite middle-segment inpainting.

Audio condition keeps the original outside [START, END]; the melody condition
(extracted from the same file, as the stock pipeline does) drives the masked
middle. Logs wall time per clip and peak GPU memory.
Run from anywhere; it chdirs into the MuseControlLite repo for its relative paths.
"""
import json, os, sys, time
REPO = "/home/md-531-3080/Desktop/MuseControlLite"
OUT = "/home/md-531-3080/Desktop/DeepMIR_final/outputs/baseline_inpaint"
os.chdir(REPO); sys.path.insert(0, REPO)

import torch, soundfile as sf
from config_inference import get_config
from MuseControlLite_setup import (setup_MuseControlLite, initialize_condition_extractors,
                                   process_musical_conditions, load_audio_file)

START, END = 14, 30  # seconds regenerated
CLIPS = [
    ("melody_condition_audio/49_piano.mp3", "A cheerful piano performance with a smooth and flowing rhythm."),
    ("melody_condition_audio/933_string.mp3", "A string ensemble with legato, melancholic melodies."),
]

cfg = get_config()
cfg.update({
    "condition_type": ["melody_stereo", "audio"],
    "audio_mask_start_seconds": START, "audio_mask_end_seconds": END,
    "musical_attribute_mask_start_seconds": 0, "musical_attribute_mask_end_seconds": 0,
    "output_dir": OUT, "show_result_and_plt": False,
})
os.makedirs(OUT, exist_ok=True)
dtype = torch.float16

t0 = time.time()
extractors, tckpt = initialize_condition_extractors(cfg)
pipe = setup_MuseControlLite(cfg, dtype, tckpt).to("cuda")
load_s = time.time() - t0
print(f"model load {load_s:.1f}s, GPU mem after load {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

log = {"load_s": round(load_s, 1), "mask_s": [START, END], "clips": []}
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    for i, (f, text) in enumerate(CLIPS):
        t1 = time.time()
        cond, cond_audio = process_musical_conditions(cfg, f, extractors, OUT, i, dtype, pipe)
        wav = pipe(extracted_condition=cond, extracted_condition_audio=cond_audio, prompt=text,
                   negative_prompt="", num_inference_steps=cfg["denoise_step"],
                   guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                   guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1,
                   audio_end_in_s=2097152 / 44100, generator=torch.Generator().manual_seed(42)).audios
        dt = time.time() - t1
        name = os.path.splitext(os.path.basename(f))[0]
        sf.write(f"{OUT}/{name}_inpainted.wav", wav[0].T.float().cpu().numpy(), pipe.vae.sampling_rate)
        orig = load_audio_file(f)
        sf.write(f"{OUT}/{name}_original.wav", orig.T.float().cpu().numpy(), pipe.vae.sampling_rate)
        print(f"[{i}] {name}: {dt:.1f}s", flush=True)
        log["clips"].append({"file": f, "seconds": round(dt, 1)})

log["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(log, open(f"{OUT}/run_log.json", "w"), indent=1)
print(json.dumps(log, indent=1))
