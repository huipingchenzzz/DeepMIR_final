"""Clips + template -> one offline html without any condition names. MUSDB audio: hand it over privately, never upload."""
import json, base64, io, random, soundfile as sf
from pathlib import Path
O = Path("/home/md-531-3080/Desktop/DeepMIR_final/outputs/listening"); K = json.loads((O / "key.json").read_text()); songs = [[] for _ in range(13)]; A = {}
for h in sorted(K): songs[K[h]["song"]].append(h); y, sr = sf.read(O / "clips" / f"{h}.flac", dtype="float32"); f = io.BytesIO(); sf.write(f, y.clip(-1, 1), sr, format="MP3", bitrate_mode="CONSTANT", compression_level=.3); A[h] = base64.b64encode(f.getvalue()).decode()
t = (Path(__file__).parent / "listening_page.html").read_text().replace("/*DATA*/null", json.dumps(dict(v="lt1", songs=songs, audio=A))); assert not any(w in t for w in ("copy_bars", "model_fill", "other_song")); (O / "聽感測試.html").write_text(t); (O / "results").mkdir(exist_ok=True); print(round(len(t) / 1e6, 1), "MB", [len(s) for s in songs])
