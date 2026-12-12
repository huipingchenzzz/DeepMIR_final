"""Tempo of each dev item from context beats, checked against the beats tracked on the UNCUT backing's gap (evaluation only)."""
import json, numpy as np, timefit as T, sys
from pathlib import Path
D = Path(T.__file__).parent.parent / "data"; I = [x for x in json.loads((D / "musdb_eval/index.json").read_text())["items"] if x["split"] == "dev"]; E = []; n = 0
for x in I:
    f = D / "snap_cache/musdb" / f"{x['id']}.npz"
    if not f.exists(): continue
    full = np.load(f)["full"]; g = T.grid(json.loads((D / "musdb_eval/items" / x["id"] / "context.json").read_text())["beats"]); t = T.period(full[(full > 13) & (full < 31)])
    if not g or not t or t[2] < .6: continue
    r = g[1] / t[0]; r = min((r * k for k in (.5, 1, 2)), key=lambda q: abs(q - 1)); b = full[(full > 14) & (full < 30)]; p = g[1] / 2; d = np.abs(b[:, None] - g[0][None]).min(1); d = np.minimum(d, np.abs(d - p)); E.append((abs(r - 1), np.median(d) * 1000)); 
    if abs(r - 1) > .02: print("off", x["id"], round(60 / g[1], 1), round(60 / t[0], 1))
E = np.array(E); print(len(E), "items: tempo within 1%%: %.2f, within 2%%: %.2f | grid vs true beats, median %.0f ms, within 50 ms: %.2f" % ((E[:, 0] < .01).mean(), (E[:, 0] < .02).mean(), np.median(E[:, 1]), (E[:, 1] < 50).mean()))
