"""Broad bevelled hair panels with a separate, transparent painted strand layer."""

from functools import lru_cache

import cv2
import numpy as np

from mesh import rgb


@lru_cache(maxsize=2)
def brush(card):
    rng = np.random.default_rng(501)
    y, x = np.mgrid[:512, :256]
    t = y / 511
    img = np.zeros((512, 256, 4), np.uint8)
    if not card:
        val = (
            185
            + 27 * np.cos((x - 120) * 0.009)
            + 49 * np.exp(-(((t - 0.46 - 0.03 * np.sin(x * 0.1)) / 0.09) ** 2))
            - 37 * t
        )
        val -= 46 * np.exp(-(((x - 5) / 17) ** 2)) + 38 * np.exp(
            -(((x - 253) / 14) ** 2)
        )
        img[:, :, :3] = np.clip(val, 0, 255).astype("uint8")[:, :, None]
        img[:, :, 3] = 255
    for i in range(12 if card else 24):
        start = rng.uniform(0.01, 0.64)
        length = rng.uniform(0.09, 0.52)
        v = np.linspace(0, 1, 28)
        path = (
            rng.uniform(0, 256)
            + rng.uniform(-22, 22) * v
            + rng.uniform(-7, 7) * np.sin(4 * v)
        )
        w = rng.uniform(1, 3 if card else 11) * np.sin(v * np.pi)
        yy = (start + length * v) * 512
        poly = np.int32(
            np.column_stack([np.r_[path + w, (path - w)[::-1]], np.r_[yy, yy[::-1]]])
        )
        k = int(
            rng.choice([65, 249, 255, 255])
            if card
            else rng.choice([161, 192, 212, 246])
        )
        cv2.fillPoly(img, [poly], (k, k, k, 255), lineType=cv2.LINE_AA)
    if not card:
        # Broken, broad reflection spanning the lock instead of a strand simulation.
        line = (
            0.43
            + 0.058 * np.sin(x * 0.017)
            + 0.016 * np.sin(x * 0.12)
            + 0.007 * np.cos(x * 0.39)
        )
        band = np.clip(1 - abs(t - line) / 0.092, 0, 1) ** 1.7
        gloss = (np.floor(band * 5) / 5)[:, :, None] * [82, 71, 26]
        img[:, :, :3] = np.minimum(255, img[:, :, :3].astype(float) + gloss)
    return cv2.imencode(".png", img)[1].tobytes()


def hair(cfg, Y, Surface):
    color = rgb(cfg.get("hair", "a41a47"))
    cut = cfg.get("cut", "Bob")
    width = 0.97 + 0.19 * cfg.get("Width", 50) / 100
    meshes = {}
    for card in [False, True]:
        P = []
        C = []
        UV = []
        F = []

        def panel(lo, hi, length, tip, shade, idx):
            bang = length > 0
            ys = (
                np.array([12.37, 11.42, 9.3, 6.3, 4.8, length + 0.75])
                if bang
                else np.array([12.3, 11.36, 9.4, 6.2, 2.7, -1, length * 0.64, length])
            )
            rx = (
                np.array([0.45, 3.91, 7.4, 8.66, 8.94, 9.03])
                if bang
                else np.array([0.4, 4.23, 7.74, 8.99, 9.48, 9.57, 9.62, 9.77])
            )
            rz = (
                np.array([0.46, 5.51, 8.91, 10.42, 10.98, 11.04])
                if bang
                else np.array([0.47, 5.73, 8.81, 10.5, 10.89, 10.9, 10.32, 9.88])
            )
            u, v = np.meshgrid([0, 0.07, 0.45, 0.92, 1], np.linspace(0, 1, len(rx)))
            a = lo + (hi - lo) * u + 0.067 * np.sin(v * 3.14 + idx * 0.64) * (v + 0.2)
            if cut == "Sweep":
                a -= 0.34 * v
            if bang:
                a += 0.095 * (1 - v)
            else:
                a += np.sign(lo + hi) * 0.035 * v
            radial = (
                np.array([-0.07, 0.04, 0.12, 0.059, -0.054])[None, :]
                + 0.12 * np.cos(idx * 3.72)
                + (0.086 if card else 0)
            )
            x = (rx[:, None] + radial) * np.sin(a) * width + 0.58 * (1 - v) ** 3
            if not bang:
                x += np.sign(lo + hi) * 0.53 * v**4
            y = ys[:, None] + (u - 0.5) * tip * v**3 + 0.65 * (1 - v) ** 4
            z = (rz[:, None] + radial) * np.cos(a) - 0.47
            if cut == "Sweep" and bang:
                y += v**3 * (1.7 + 2.2 * np.cos(a * 3))
            if cut == "Long" and not bang:
                x += np.sin(a) * v**3 * 1.25
            xyz = np.stack([x, Y + y, z], 2)

            def sheet(points, reverse):
                ids = np.arange(len(P), len(P) + u.size).reshape(u.shape)
                P.extend(points.reshape(-1, 3))
                C.extend(
                    np.tile(
                        (color * (2.05 if card else 1.34) * shade + 0.006)
                        * (0.42 if reverse else 1),
                        (u.size, 1),
                    )
                )
                UV.extend(np.stack([u, v], 2).reshape(-1, 2))
                for j in range(len(ids) - 1):
                    for k in range(4):
                        a, b = ids[j, k : k + 2]
                        d, e = ids[j + 1, k : k + 2]
                        F.extend(
                            [[a, b, d], [d, b, e]]
                            if reverse
                            else [[a, d, b], [d, e, b]]
                        )
                return ids

            ids = sheet(xyz, False)
            if card:
                return
            inside = xyz.copy()
            inside[:, :, 0] *= 0.92
            inside[:, :, 2] *= 0.92
            inside[:, :, 1] -= 0.07
            sheet(inside, True)
            rim = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, ::-1], ids[-2:0:-1, 0]]
            for a, b in zip(rim, np.roll(rim, -1)):
                F.extend([[a, b, a + u.size], [a + u.size, b, b + u.size]])

        for i, (l, r) in enumerate(
            zip(
                [-0.84, -0.48, -0.15, 0.112, 0.34, 0.61],
                [-0.48, -0.15, 0.112, 0.34, 0.61, 0.84],
            )
        ):
            panel(
                l - 0.031,
                r + 0.032,
                [2.91, 3.23, 3.03, 3.31, 3.19, 2.69][i],
                [1.03, 0.27, -0.15, 0.31, -0.42, -0.98][i],
                0.83 + 0.16 * (i % 3),
                i,
            )
        for side in (-1, 1):
            for i, (l, r) in enumerate(
                zip([0.697, 1.05, 1.48, 2, 2.55], [1.05, 1.48, 2, 2.55, 3.16])
            ):
                length = (
                    [-8.9, -10.3, -9.55, -8.7, -8.3]
                    if cut == "Bob"
                    else [-14, -19, -21, -21, -19]
                    if cut == "Long"
                    else [-9.7, -6, -6.7, -6.5, -6]
                )[i]
                panel(
                    side * l - 0.046 if side > 0 else -r - 0.046,
                    side * r + 0.046 if side > 0 else -l + 0.046,
                    length,
                    side * (0.95 if i % 2 else -0.77),
                    [1.06, 0.94, 0.83, 0.81, 0.7][i],
                    i + 6,
                )
        surface = Surface(
            np.array(P), np.array(C), np.array(F), np.array(UV), brush(card)
        )
        surface.masked = card
        meshes["Brush cards" if card else "Hair"] = surface
    return meshes
