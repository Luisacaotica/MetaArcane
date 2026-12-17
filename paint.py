"""Bake planar brush masks into a UV atlas for the face."""

import cv2
import numpy as np


def atlas(eye, ew, eh, tilt, brow, nose, nw, mouth, mw, amount, freckles):
    size = 1024
    rng = np.random.default_rng(63)
    base = 200.0
    canvas = np.full((size, size, 3), base, np.float32)

    def pixel(x, y):
        return ((x + 10) * size / 20, (12.5 - y) * size / 25)

    def stroke(points, tone, opacity, soft=0.035):
        pts = np.int32([pixel(s * x, y) for x, y in points])
        blur = max(0.5, soft * 46)
        pad = round(blur * 3) + 1
        x, y, w, h = cv2.boundingRect(pts)
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        dst = canvas[y0 : y + h + pad, x0 : x + w + pad]
        if not dst.size:
            return
        mask = np.zeros(dst.shape[:2], np.float32)
        cv2.fillPoly(mask, [pts - np.int32([x0, y0])], 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), blur)
        dst += (np.float32(tone) - dst) * (mask * opacity)[..., None]

    umber = [92, 57, 79]
    cool = [104, 112, 164]
    ochre = [247, 197, 157]
    light = [264, 261, 256]
    for s in (-1, 1):
        E = eye
        a, b = E - ew, E + ew
        # Broken triangular planes under the zygoma, temple and jaw.
        stroke(
            [
                (3.3, -4.9),
                (6.7, -2.1),
                (7.7, -2.6),
                (5.2, -7.4),
                (2, -9.4),
                (3.6, -7.8),
            ],
            cool,
            0.3,
            0.24,
        )
        stroke([(4.7, -3.7), (6.9, -2.5), (5.4, -5.3), (3, -7.1)], umber, 0.14, 0.13)
        stroke(
            [(1.4, -1.3), (4.4, -1.45), (6.6, -0.52), (5.2, -2.55), (3, -2.9)],
            light,
            0.53,
            0.18,
        )
        stroke(
            [(3.35, -2.06), (5.92, -1.17), (4.75, -1.97), (3.8, -2.26)],
            light,
            0.43,
            0.045,
        )
        stroke([(5, 2.3), (7.8, 4.8), (7.1, -1.7), (5.1, -0.72)], cool, 0.43, 0.36)
        stroke(
            [(0, -10.8), (3.6, -9.3), (6.3, -6.1), (5.1, -8.96), (1.5, -11)],
            umber,
            0.61,
            0.13,
        )
        stroke([(0, -9.5), (1.9, -8.6), (1.3, -8.23), (0, -8.31)], light, 0.48, 0.22)
        # Socket, tear trough, orbital ridge and lid.
        stroke(
            [
                (0.54, brow + 0.1),
                (E, brow + 0.48),
                (b + 1.4, 1.7),
                (b + 0.57, -0.55),
                (E, -1.54),
                (a - 0.3, -0.9),
            ],
            umber,
            0.61,
            0.32,
        )
        stroke(
            [
                (a - 0.83, brow - 0.1),
                (a + 0.3, brow + 0.12),
                (E + 1, brow + 0.38),
                (b + 0.6, 0.26),
                (a, 0.02),
            ],
            umber,
            0.55,
            0.13,
        )
        stroke(
            [
                (a - 0.27, -0.11),
                (E, -eh - 0.36),
                (b + 0.83, 0.22),
                (E + 0.75, -eh - 0.58),
                (E - 0.8, -eh - 0.49),
            ],
            umber,
            0.7,
            0.12,
        )
        stroke(
            [
                (a + 0.2, -0.6),
                (E - 0.28, -eh - 0.7),
                (b - 0.48, -eh - 0.27),
                (E, -eh - 0.88),
            ],
            umber,
            0.56,
            0.044,
        )
        stroke(
            [
                (E - 0.3, -eh - 0.06),
                (E + 0.86, -eh + 0.14),
                (b - 0.2, -0.28),
                (E + 0.2, -eh - 0.23),
            ],
            ochre,
            0.62,
            0.05,
        )
        stroke(
            [(a + 0.03, 0.34), (E - 0.35, eh + 0.54), (b, 0.62), (E, eh + 0.78)],
            umber,
            0.83,
            0.05,
        )
        stroke(
            [
                (a + 0.13, 0.55),
                (E - 0.45, eh + 0.51),
                (E + 0.75, eh + 0.35),
                (E - 0.33, eh + 0.23),
            ],
            light,
            0.48,
            0.048,
        )
        stroke(
            [(E + 0.2, brow + 0.05), (b + 0.88, brow - 0.3), (b + 0.29, 1.16)],
            light,
            0.56,
            0.12,
        )
        # Bridge, alar fold, philtrum, vermilion border.
        stroke(
            [
                (0.34 * nw, 1.4),
                (0.96 * nw, 0.78),
                (1.02 * nw, -1.4),
                (1.53 * nw, nose + 0.02),
                (0.55 * nw, nose + 0.88),
            ],
            umber,
            0.46,
            0.15,
        )
        stroke(
            [
                (0.3 * nw, -0.9),
                (0.57 * nw, -1.7),
                (1.45 * nw, nose + 0.04),
                (0.57 * nw, nose + 0.61),
            ],
            cool,
            0.33,
            0.065,
        )
        stroke(
            [
                (0, nose - 0.6),
                (1.48 * nw, nose - 0.05),
                (0.74 * nw, nose + 0.04),
                (0, nose - 0.17),
            ],
            umber,
            0.69,
            0.052,
        )
        stroke(
            [
                (0, nose + 0.17),
                (0.59 * nw, nose + 0.53),
                (0.22 * nw, nose + 0.89),
                (0, nose + 0.95),
            ],
            light,
            0.96,
            0.075,
        )
        stroke(
            [(1.2 * nw, nose + 0.42), (1.57 * nw, nose - 0.23), (2.31, nose - 0.94)],
            umber,
            0.44,
            0.063,
        )
        stroke(
            [(0, nose - 0.39), (0.56, mouth + 0.72), (0, mouth + 0.43)],
            umber,
            0.42,
            0.12,
        )
        stroke(
            [
                (mw - 0.38, mouth + 0.24),
                (mw + 0.39, mouth - 0.22),
                (mw - 0.41, mouth - 0.22),
            ],
            umber,
            0.75,
            0.06,
        )
        stroke(
            [
                (0, mouth - 0.52),
                (1.51, mouth - 0.58),
                (0.62, mouth - 1.22),
                (0, mouth - 1.32),
            ],
            umber,
            0.49,
            0.11,
        )
        for i in range(460):
            x = rng.uniform(0.3, 6.7)
            y = rng.uniform(-7, 5)
            L = rng.uniform(0.06, 0.56)
            slope = rng.uniform(-0.63, 0.22) if y < 0 else rng.uniform(0.11, 0.5)
            stroke(
                [(x, y), (x + L, y + slope * L), (x + 0.3 * L, y - 0.067)],
                light if i % 2 else umber,
                rng.uniform(0.055, 0.22),
                0.012,
            )
        for _ in range(round(freckles * 335)):
            x = rng.uniform(0.54, 5.95)
            y = rng.normal(-2.31, 0.53)
            cv2.circle(
                canvas,
                tuple(np.int32(pixel(s * x, y))),
                int(rng.choice([1, 1, 2, 3])),
                (128, 87, 89),
                -1,
            )
        stroke(
            [(0.65, 2.28), (2, 3.4), (5.6, 4.9), (3.6, 5.84), (0.35, 4.85)],
            light,
            0.23,
            0.29,
        )
        stroke([(1.2, -1.41), (2.62, -1.8), (1.18, -2.9)], light, 0.36, 0.064)
        stroke(
            [(a - 0.06, -0.39), (a + 0.81, -0.95), (a + 0.45, -0.99)],
            light,
            0.68,
            0.029,
        )
        stroke(
            [
                (1.38 * nw, nose + 0.29),
                (1.06 * nw, nose - 0.08),
                (1.34 * nw, nose + 0.01),
            ],
            light,
            0.79,
            0.027,
        )
        stroke(
            [
                (0.07, nose + 0.34),
                (0.42 * nw, nose + 0.57),
                (0.29 * nw, nose + 0.69),
                (0.05, nose + 0.57),
            ],
            light,
            0.99,
            0.026,
        )
        stroke(
            [(0, mouth + 0.47), (0.67, mouth + 0.87), (0.37, mouth + 0.87)],
            light,
            0.88,
            0.044,
        )
        stroke(
            [(0.15, 2.06), (0.56, 1.21), (1.29, 1.09), (1.91, 1.47), (2.3, 1.69)],
            umber,
            0.61,
            0.037,
        )
        stroke(
            [(0.04, 1.96), (0.57, 1.99), (0.32, 0.68), (0, 0.29)], light, 0.77, 0.055
        )
        stroke(
            [(0.75, 0.65), (1.38, -0.61), (0.82, -1.62), (0.49, -0.61)],
            umber,
            0.5,
            0.032,
        )
        stroke(
            [(1.72, -0.89), (3.94, -1.1), (5.47, -0.51), (3.71, -1.44)],
            umber,
            0.66,
            0.063,
        )
        stroke(
            [(1.11, -0.48), (2.63, -1.49), (4.01, -1.88), (2.48, -1.79)],
            light,
            0.85,
            0.044,
        )
        stroke(
            [(1.19, -1.08), (2.38, -1.88), (3.4, -3.42), (1.73, -2.4)],
            light,
            0.52,
            0.044,
        )
        stroke(
            [
                (1.49, nose + 0.32),
                (1.66, nose - 0.11),
                (0.88, nose - 0.25),
                (1.34, nose - 0.01),
            ],
            umber,
            0.79,
            0.039,
        )
        stroke(
            [(2.22, mouth - 0.22), (2.98, mouth - 0.11), (1.95, mouth + 0.18)],
            umber,
            0.57,
            0.065,
        )
        stroke(
            [(0, -8.14), (1.27, -8.69), (0.45, -9.12), (0, -9.28)], light, 0.61, 0.079
        )
        for _ in range(round(freckles * 182)):
            x = rng.uniform(0.29, 4.1)
            y = (
                rng.uniform(2.42, 5.01)
                if rng.random() < 0.49
                else rng.uniform(-2.9, -0.82)
            )
            cv2.circle(
                canvas,
                tuple(np.int32(pixel(s * x, y))),
                rng.integers(1, 4).item(),
                (135, 105, 112),
                -1,
            )
    stroke(
        [(-0.14, 0.73), (0.23, 0.57), (0.11, nose + 1.34), (-0.24, nose + 1.09)],
        light,
        0.55,
        0.14,
    )
    canvas += rng.normal(0, 2.35, (size, size, 1)).astype("f")
    canvas = base + amount * (canvas - base)
    canvas[:10, :10] = 255
    return cv2.imencode(
        ".png",
        np.uint8(canvas.clip(0, 255))[:, :, ::-1],
        [cv2.IMWRITE_PNG_COMPRESSION, 2],
    )[1].tobytes()
