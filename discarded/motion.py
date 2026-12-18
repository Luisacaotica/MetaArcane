"""Read wide blendshape CSV with seconds in the first column."""

import csv
import io

import numpy as np


def read_clip(data, names):
    reader = csv.DictReader(io.StringIO(data.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("Missing header")
    keys = {k.lower().strip(): k for k in reader.fieldnames}
    columns = [keys.get(n.lower()) for n in names]
    if not any(columns):
        raise ValueError("No recognized channels")
    frames = []
    for row in reader:
        t = float(row[reader.fieldnames[0]])
        if t < 0 or (frames and t <= frames[-1][0]):
            raise ValueError("Expected increasing seconds")
        frames.append([t] + [float(row[k]) if k else 0 for k in columns])
        if len(frames) > 18000:
            raise ValueError("Clip too long")
    a = np.array(frames, dtype=np.float32)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid clip")
    a[:, 0] -= a[0, 0]
    if np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("Invalid timing")
    return a[:, 0], a[:, 1:].clip(0, 1)
