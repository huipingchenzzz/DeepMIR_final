"""MUSDB dev: how much of the sung tune survives for each key-snapping strength (lam) and beat-snapping strength (alpha)."""
from render_v8 import *
import hum2notes as HN, pickle
from diag_fidelity import T, roll, cmp
PAR = json.loads((ROOT / "data/reattack.json").read_text())


def notes9(y16, x, p, rate, shift, ck, g, lam=1., alpha=.5, par=PAR, merge_short=.08, cents=None):
    """-> [[t0, t1, midi]] in song time and key (no octave move). alpha = how far onsets go to the nearest 16th (0 = as sung, 1 = on the grid)"""
    prof = np.roll(H.S["pr"][int(ck[1] == "minor")], int(ck[0]) - shift); N = HN.notes(y16, x, p, prof, lam, par); M = []
    for s, e, n in N:                                                                      # very short passing tones join the longer neighbour they glide into
        if M and s - M[-1][1] < .03 and M[-1][1] - M[-1][0] < merge_short: s = M[-1][0]; M.pop()
        M.append([s, e, n])
    M = [m for m in M if m[1] - m[0] >= .06]
    if not M: return []
    ix = np.arange(len(g)); t = [[START + s * rate, START + e * rate, n] for s, e, n in M]; on = np.interp([z[0] for z in t], g, ix); q = snap.quantize(on); z = np.interp(on + alpha * (q - on), ix, g); out = []
    for k, (s, e, n) in enumerate(t):
        e2 = z[k + 1] if k + 1 < len(t) and t[k + 1][0] - e < .06 else min(e + z[k] - s, z[k + 1] if k + 1 < len(t) else 99)
        s2, e2 = max(z[k], START), min(e2, END - .05)
        if e2 - s2 > .05: out.append([float(s2), float(e2), int(n + shift)])
    return out


if __name__ == "__main__":
    I = [x for x in json.loads((K.DST / "index.json").read_text())["items"] if x["split"] == "dev"]; TB = json.loads((ROOT / "outputs/true_beats_dev.json").read_text()); F = ROOT / "data/hum_f0_dev.pkl"
    if F.exists(): Z = pickle.loads(F.read_bytes())
    else:
        Z = {}
        for it in I: y = librosa.resample(sf.read(K.DST / "items" / it["id"] / "hum.flac", dtype="float32")[0], orig_sr=SR, target_sr=16000); Z[it["id"]] = (y, *snap.track(y))
        F.write_bytes(pickle.dumps(Z))
    D = []
    for it in I:
        y, x, p = Z[it["id"]]; B = np.array(TB[it["id"]])
        if len(B) < 20: continue
        g, s = song_grid(B); h = np.full(len(T), np.nan); u = np.clip(((T - START) / it["hum_rate"] * 100).astype(int), 0, len(x) - 1); z = np.where(p > .5, x - snap.tuning(x, p > .5) + it["true_shift"], np.nan); h = z[u]
        c = np.bincount([int(n[2]) % 12 for n in it["ref_notes"]], weights=[n[1] - n[0] for n in it["ref_notes"]], minlength=12)
        key = max(((float(c @ np.roll(H.S["pr"][m], t)), (t, "minor" if m else "major")) for m in (0, 1) for t in range(12)))[1]; D.append((it, y, x, p, g, h, key))
    print(len(D), "items; match of notes to the sung pitch curve: covered / right at that instant / right within 0.1 s; notes per 16 s")
    print("v8 (lam 2, full beat snap)", np.mean([cmp(h, roll(snap_notes(it, dict(shift=it["true_shift"]), k, g))) for it, y, x, p, g, h, k in D[::4]], 0).round(3), flush=True)
    for lam in (0., .5, 1., 2.):
        for al in (0., .5, 1.): N = [notes9(y, x, p, it["hum_rate"], it["true_shift"], k, g, lam, al) for it, y, x, p, g, h, k in D]; print(f"lam={lam} alpha={al}", np.mean([cmp(d[5], roll(n)) for d, n in zip(D, N)], 0).round(3), round(float(np.mean([len(n) for n in N])), 1), "| vs reference notes", np.mean([cmp(roll(d[0]["ref_notes"]), roll(n)) for d, n in zip(D, N)], 0).round(3), flush=True)
