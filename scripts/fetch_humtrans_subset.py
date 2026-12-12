"""Pick a balanced subset of the HumTrans TEST split and fetch only those wavs.

Selection: first repetition only, every (song, segment) covered at least once,
then filled round-robin across singers up to N. Wavs are pulled out of the
remote 14.7 GB zip with HTTP range requests (remotezip), not downloaded whole.
MIDI labels come from all_midi.zip (already local).
"""
import argparse, json, random, zipfile
from collections import defaultdict
from pathlib import Path
from remotezip import RemoteZip

URL = "https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main/all_wav.zip"

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/home/md-531-3080/Desktop/DeepMIR_final/data/humtrans")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
root = Path(args.root)

keys = json.loads((root / "train_valid_test_keys.json").read_text())["TEST"]
rng = random.Random(args.seed)

def parts(k):
    p = k.split("_")
    return dict(person=p[0], song=p[1], seg=p[1] + "_" + p[2], rep=p[3])

rep1 = [k for k in sorted(keys) if parts(k)["rep"] == "1"]
pool = rep1 if len(rep1) >= args.n else sorted(keys)

# 1) cover every segment once, preferring the least-used singer
chosen, used = [], defaultdict(int)
by_seg = defaultdict(list)
for k in pool:
    by_seg[parts(k)["seg"]].append(k)
for seg in sorted(by_seg):
    cands = by_seg[seg][:]
    rng.shuffle(cands)
    k = min(cands, key=lambda c: used[parts(c)["person"]])
    chosen.append(k); used[parts(k)["person"]] += 1

# 2) fill round-robin across singers
rest = defaultdict(list)
for k in pool:
    if k not in chosen:
        rest[parts(k)["person"]].append(k)
for v in rest.values():
    rng.shuffle(v)
while len(chosen) < args.n and any(rest.values()):
    for person in sorted(rest, key=lambda p: used[p]):
        if rest[person] and len(chosen) < args.n:
            chosen.append(rest[person].pop()); used[person] += 1

chosen.sort()
(root / "subset_keys.json").write_text(json.dumps(chosen, indent=1))
print(f"selected {len(chosen)} from pool {len(pool)}; per singer {dict(sorted(used.items()))}")

# wavs: range-fetch only the chosen members
wav_dir = root / "wav"; wav_dir.mkdir(exist_ok=True)
with RemoteZip(URL) as z:
    names = {Path(n).stem: n for n in z.namelist() if n.endswith(".wav")}
    for i, k in enumerate(chosen, 1):
        out = wav_dir / f"{k}.wav"
        if out.exists():
            continue
        out.write_bytes(z.read(names[k]))
        if i % 20 == 0:
            print(f"  wav {i}/{len(chosen)}", flush=True)

# midis: from the local zip
midi_dir = root / "midi"; midi_dir.mkdir(exist_ok=True)
with zipfile.ZipFile(root / "all_midi.zip") as z:
    mnames = {Path(n).stem: n for n in z.namelist() if n.endswith(".mid")}
    missing = [k for k in chosen if k not in mnames]
    for k in chosen:
        if k in mnames:
            (midi_dir / f"{k}.mid").write_bytes(z.read(mnames[k]))
print(f"done: {len(list(wav_dir.glob('*.wav')))} wav, {len(list(midi_dir.glob('*.mid')))} mid, missing midi {missing[:5]}")
