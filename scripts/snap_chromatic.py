"""How many intended out-of-scale notes does key-aware decoding remove? (HumTrans test half, reference key)"""
import snap_eval_humtrans as H, json, numpy as np, snap, pilot_like
F = H.f0s(); K = list(F); RK = H.refkeys(K); ss = sorted({k.split("_")[1] for k in K}); T = [k for k in K if k.split("_")[1] not in set(ss[::2])]; par = json.loads((H.C / "params.json").read_text())
for nm, lam in (("no key", 0), ("lam 1.5", 1.5), ("lam 3", 3), ("tuned lam %g" % par["lam"], par["lam"])):
    c = {0: [], 1: []}; acc = []
    for k in T:
        x, v = F[k]; L = H.merge(H.label(k)[0]); q = [n[2] % 12 for n in L]; N0 = snap.decode(x, v, None, par=par); key = RK[k]
        rot = min(range(12), key=lambda o: H.align([(n[2] + o) % 12 for n in H.merge(N0)], q)[0])
        N = snap.decode(x, v, np.roll(np.log(np.exp(H.PR[key[1]]) / np.exp(H.PR[key[1]]).sum()), key[0] - rot) if lam else None, lam=lam, par=par)
        d, M = H.align([(n[2] + rot) % 12 for n in H.merge(N)], q); hit = {j for _, j in M}; acc.append(max(0, 1 - d / len(q)))
        sc = {(key[0] + s) % 12 for s in ([0, 2, 4, 5, 7, 9, 11] if key[1] == 0 else [0, 2, 3, 5, 7, 8, 10, 11])}
        for j, p in enumerate(q): c[int(p not in sc)].append(j in hit)
    print(f"{nm:14s} acc {np.mean(acc):.3f}  in-scale notes kept {np.mean(c[0]):.3f} (n={len(c[0])})  out-of-scale kept {np.mean(c[1]):.3f} (n={len(c[1])})")
