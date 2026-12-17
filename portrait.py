"""UV paint for the ICT neutral. Marks follow the deformed surface."""

from functools import lru_cache

import cv2
import numpy as np

from paint import atlas


@lru_cache(maxsize=6)
def portrait(brush, freckles, iris, gaze, size, age):
    data = atlas(
        3.17,
        1.36,
        0.48,
        0.11,
        2.15,
        -4.65,
        1.22,
        -7,
        2.53,
        0.11 + 0.28 * brush,
        freckles * 0.42,
    )
    im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)[:, :, ::-1].copy()

    def stroke(pts, col, opacity=1):
        poly = np.int32([[(10 + s * x) * 51.2, (12.5 - y) * 40.96] for x, y in pts])
        if opacity == 1:
            cv2.fillPoly(im, [poly], col, lineType=cv2.LINE_AA)
        else:
            x, y, w, h = cv2.boundingRect(poly)
            dst = im[y : y + h, x : x + w]
            over = dst.copy()
            cv2.fillPoly(over, [poly - np.int32([x, y])], col, lineType=cv2.LINE_AA)
            cv2.addWeighted(over, opacity, dst, 1 - opacity, 0, dst)

    rng = np.random.default_rng(43)
    for s in [-1, 1]:
        # Tapered arches and short ochre strokes at the brow roots.
        stroke(
            [
                (0.89, 1.66),
                (1.17, 2.29),
                (2.27, 2.39),
                (4.03, 2.95),
                (4.7, 2.75),
                (5.89, 1.54),
                (4.24, 2.39),
                (3.58, 2.32),
                (1.7, 1.64),
            ],
            (53, 34, 45),
        )
        for j in range(34):
            x = 1.06 + j * 0.101
            y = 1.81 + 0.18 * (x - 1) + rng.uniform(-0.09, 0.09)
            l = rng.uniform(0.35, 0.68)
            stroke(
                [(x, y), (x + 0.08, y + 0.04), (x + 0.16 * j / 10 - 0.1, y + l)],
                (31, 20, 31) if j % 3 else (111, 78, 70),
                0.31,
            )
        stroke(
            [
                (1.67, -0.32),
                (2.23, 0.28),
                (2.87, 0.56),
                (3.67, 0.64),
                (4.33, 0.38),
                (4.96, 0.18),
                (4.46, -0.17),
                (3.81, 0.14),
                (2.79, 0.23),
                (2.19, -0.04),
            ],
            (42, 18, 37),
        )
        stroke(
            [
                (1.88, -0.41),
                (2.89, -0.63),
                (3.82, -0.57),
                (4.5, -0.14),
                (3.91, -0.42),
                (2.78, -0.48),
            ],
            (96, 51, 60),
        )
        stroke(
            [
                (1.7, 0.12),
                (2.41, 0.85),
                (3.42, 1.01),
                (4.62, 0.68),
                (3.43, 0.91),
                (2.53, 0.74),
            ],
            (106, 63, 69),
            0.34,
        )
        stroke(
            [(1.68, -0.64), (3.62, -1.01), (4.76, -0.48), (3.62, -1.34), (2.98, -1.32)],
            (116, 62, 74),
            0.19,
        )
        stroke(
            [(0.36, -4.6), (0.86, -4.27), (1.27, -4.4), (1.48, -4.67), (0.92, -4.51)],
            (94, 36, 41),
        )
        stroke(
            [
                (0, -6.14),
                (0.72, -6.02),
                (1.68, -6.45),
                (2.6, -7.15),
                (1.23, -6.96),
                (0, -7.1),
            ],
            (147, 71, 94),
        )
        stroke(
            [
                (0, -6.93),
                (1.14, -6.86),
                (2.58, -7.13),
                (1.64, -7.73),
                (0.84, -7.98),
                (0, -8.01),
            ],
            (200, 107, 132),
        )
        stroke(
            [(0, -7.11), (1.01, -6.92), (2.55, -7.13), (1.41, -7.17), (0, -7.22)],
            (63, 28, 47),
        )
        for j in range(18):
            x = rng.uniform(0, 1.63)
            stroke(
                [(x, -7.23), (x + 0.04, -7.32), (x + 0.14, -7.79 + 0.2 * x)],
                (99, 39, 53),
                0.22,
            )
        stroke(
            [(0.04, -7.52), (0.76, -7.36), (1.1, -7.43), (0.48, -7.63)],
            (255, 198, 193),
            0.48 if s < 0 else 0.26,
        )
        for i in range(3):
            stroke(
                [
                    (0, 3.73 + i * 0.39),
                    (1.42, 3.81 + i * 0.39),
                    (2.83, 3.71 + i * 0.39),
                    (1.25, 3.73 + i * 0.39),
                ],
                (130, 89, 91),
                age * 0.31,
            )
        stroke(
            [(1.9, -0.78), (3.66, -1.08), (4.72, -0.23), (4.02, -1.24), (3.01, -1.5)],
            (146, 82, 101),
            0.13,
        )
        stroke(
            [(1.22, -0.9), (2.71, -1.49), (4.93, -2.31), (3.22, -2.19)],
            (255, 226, 208),
            0.27,
        )
        stroke([(1.61, -3.54), (2.41, -5.09), (1.95, -4.64)], (151, 86, 85), 0.07)
        stroke(
            [(0.53, -4.75), (1.02, -4.27), (1.42, -4.56), (1.18, -4.89)],
            (100, 41, 46),
            0.7,
        )
        stroke([(0.06, -7.55), (0.67, -7.44), (0.56, -7.6)], (255, 245, 239), 0.84)
    # Airy glazes soften the paint between angular marks.
    yy, xx = np.mgrid[:1024, :1024]
    xx = abs(xx / 51.2 - 10)
    yy = 12.5 - yy / 40.96

    def wash(col, w):
        im[:] = im * (1 - w[:, :, None]) + np.array(col) * w[:, :, None]

    wash(
        [236, 165, 178],
        0.41 * np.exp(-(((xx - 4.55) / 2.07) ** 2) - ((yy + 2.17) / 1.37) ** 2),
    )
    wash(
        [224, 147, 167], 0.42 * np.exp(-((xx / 1.84) ** 2) - ((yy + 3.88) / 0.85) ** 2)
    )
    wash(
        [140, 66, 83],
        0.38 * np.exp(-(((xx - 3.2) / 1.46) ** 2) - ((yy + 0.81) / 0.24) ** 2),
    )
    wash(
        [251, 219, 201], 0.36 * np.exp(-((xx / 1.35) ** 2) - ((yy + 9.47) / 0.76) ** 2)
    )
    wash(
        [156, 87, 96],
        0.42 * np.exp(-(((xx - 1.06) / 0.6) ** 2) - ((yy + 4.51) / 0.39) ** 2),
    )
    wash(
        [255, 244, 234], 0.79 * np.exp(-((xx / 0.44) ** 2) - ((yy + 3.56) / 0.23) ** 2)
    )
    wash(
        [159, 84, 107],
        0.24 * np.exp(-(((xx - 3.46) / 1.86) ** 2) - ((yy - 0.68) / 0.62) ** 2),
    )
    im = cv2.GaussianBlur(im, (7, 7), 1.48)
    fade = np.clip((xx - 5.8) / 2, 0, 1)[:, :, None]
    fade = np.maximum(fade, np.clip((yy - 3.4) / 4, 0, 1)[:, :, None])
    fade = np.maximum(fade, np.clip((-yy - 9.1) / 2.3, 0, 1)[:, :, None])
    # Match the neutral body multiplier at every projection boundary.
    painted = np.minimum(im.astype("f") * [1.32, 1.245, 1.225], 255)
    im[:] = painted * (1 - fade) + 255 * fade
    # Dedicated eye islands across the unused upper strip of the atlas.
    im[:106] = [240, 224, 213]
    v, u = np.mgrid[:106, :216]
    dx = (u - 108) / 64 - (gaze - 0.5) * 1.32
    dy = (v - 52) / 64 + 0.026
    d = np.hypot(dx, dy) / (0.498 + 0.28 * size)
    base = np.array(list(bytes.fromhex(iris)))
    shade = 1.17 + 1.21 * dy + 0.08 * np.sin(33 * np.arctan2(dy, dx))
    eye = np.where((d < 1)[..., None], base * shade[..., None], [255, 241, 232])
    eye[(d < 0.52) | ((d > 0.88) & (d < 1.04))] = [30, 21, 34]
    eye *= np.clip(0.79 + 1.08 * dy[..., None], 0.39, 1.12)
    eye[np.hypot(dx + 0.174, dy + 0.13) < 0.13] = 255
    eye[np.hypot(dx - 0.23, dy - 0.18) < 0.047] = [224, 239, 251]
    # A broad reflected sky along the iris, a fine secondary glint below.
    eye += np.exp(-((dx - 0.14) ** 2 / 0.074 + (dy - 0.39) ** 2 / 0.016))[
        :, :, None
    ] * [39, 52, 57]
    eye += np.exp(-((dx + 0.27) ** 2 / 0.014 + (dy + 0.09) ** 2 / 0.02))[:, :, None] * [
        85,
        78,
        75,
    ]
    eye[np.hypot(dx - 0.29, dy - 0.19) < 0.072] = [235, 237, 238]
    im[:106, 400:616] = cv2.GaussianBlur(eye.clip(0, 255).astype("uint8"), (7, 7), 1.37)
    im[:12, :12] = 255
    im[992:] = 255
    im[964:992] = np.uint8(
        im[964:992] * (np.arange(28)[::-1, None, None] / 28)
        + 255 * (np.arange(1, 29)[:, None, None] / 28)
    )
    # Second UV panel. Garment edges follow the same bind vertices in every pose.
    v, u = np.mgrid[:1024, :1024]
    x = abs((u / 1024 - 0.5) * 44)
    y = 16 + (1 - v / 1024) * 76
    vest = (
        (y > 30.8 - 0.021 * np.minimum(x, 10) ** 2)
        & (y < 44.4 - 0.006 * x**2)
        & (x < 16.6)
    )
    strap = (x > 8.6) & (x < 11.7) & (y < 31) & (y > 18.16)
    shorts = (y > 58.6 - 0.009 * x * x) & (y < 84 - 0.004 * x * x) & (x < 20.6)
    cloth = np.full_like(im, 255)
    cloth[vest | strap | shorts] = [22, 29, 43]
    cloth[
        (vest | shorts)
        & ((abs(y - 43 + 0.006 * x**2) < 0.3) | (abs(y - 60 + 0.009 * x * x) < 0.29))
    ] = [34, 42, 57]
    im = np.concatenate([im, cloth], axis=1)
    return cv2.imencode(".png", im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])[
        1
    ].tobytes()
