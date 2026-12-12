"""The earlier simple hum -> notes rule (round + median filter + absorb <80 ms), on a cached f0 track."""
import numpy as np
from scipy.ndimage import median_filter
from snap import tuning


def notes(x, v):
    q = np.where(v, np.round(median_filter(x - tuning(x, v), 15)), -1).astype(int); e = np.flatnonzero(np.diff(q)) + 1; o = []
    for a, b in zip(np.r_[0, e], np.r_[e, len(q)]):
        if o and (b - a < 8 or q[a] == o[-1][2]): o[-1][1] = b
        else: o.append([a, b, q[a]])
    return [[a / 100, b / 100, int(p)] for a, b, p in o if p >= 0]
