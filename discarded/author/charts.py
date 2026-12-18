"""Recover native corner seams and transfer them through subdivision."""

import numpy as np
from pathlib import Path


def obj(name, count):
    lines = Path("local/" + name).read_text().splitlines()
    v = np.array([l.split()[1:4] for l in lines if l.startswith("v ")], float)
    f = [
        np.array([k.split("/")[:2] for k in l.split()[1:]], int) - 1
        for l in lines
        if l.startswith("f ")
    ][:count]
    return v, f


def charts():
    h, fh = obj("head", 24692)
    b, fb = obj("body", 13378)
    head = np.array(fh[:14034])
    body = np.array(fb)
    hv = head[h[head[:, :, 0], 1].mean(1) > -9.6, :, 1]
    bv = body[b[body[:, :, 0], 1].mean(1) < 6.025, :, 1] + 100000
    corners = np.vstack([hv, bv])
    # The neck transition opens at the center back only.
    neck = []
    for i in range(16):
        A = (5 * i + np.arange(6) + 40) % 80 + 200000
        C = (3 * i + np.arange(4) + 24) % 48 + 300000
        if i == 7:
            A[-1] += 80
            C[-1] += 48
        neck.extend(
            [
                [C[0], C[1], A[1], A[0]],
                [C[1], A[3], A[2], A[1]],
                [C[1], C[2], A[4], A[3]],
                [C[2], C[3], A[5], A[4]],
            ]
        )
    more = []
    keys = {}

    def uv(*indices):
        key = tuple(sorted(indices))
        return keys.setdefault(key, len(keys) + 400000)

    for f in fh[14034:]:
        ids = f[:, 1]
        for j, k in enumerate(ids):
            more.append(
                [uv(k), uv(k, ids[(j + 1) % len(f)]), uv(*ids), uv(ids[j - 1], k)]
            )
    return np.vstack([corners, neck, more]), len(hv), len(bv)


if __name__ == "__main__":
    ids, nh, nb = charts()
    np.savez("local/seams.npz", ids=ids, nh=nh, nb=nb)
    print(ids.shape, nh, nb)
