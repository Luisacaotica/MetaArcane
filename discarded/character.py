import numpy as np
from numpy import cos, exp, pi, sin
from scipy.interpolate import PchipInterpolator

from mesh import Mesh, export, grid, rgb
from paint import atlas


def g(x):
    return exp(-x * x)


def build(settings, lod=0):
    q = [1, 0.67, 0.43][lod]

    def res(n):
        return max(4, round(n * q))

    def val(key, default=50):
        return np.clip(float(settings.get(key, default)), 0, 100) / 100

    skin = rgb(settings.get("skin", "e9b59e"))
    hair = rgb(settings.get("hair", "254962"))
    iris = rgb(settings.get("iris", "4d8cb4"))
    ink = rgb("211321")
    style = val("Stylize", 76)
    brush = val("Brushwork", 64)
    age = val("Wrinkles", 20)
    width = 0.84 + 0.32 * val("Width")
    jaw = 0.72 + 0.56 * val("Jaw", 56)
    eye = 2.45 + 1.3 * val("Spacing")
    ew = (1.22 + 0.76 * style) * (0.72 + 0.56 * val("Eye size"))
    eh = (0.5 + 0.335 * style) * (0.75 + 0.5 * val("Openness"))
    tilt = val("Tilt", 65) * 0.72 - 0.22
    brow = 1.18 + 1.1 * val("Brow height")
    nose = -3 - 1.8 * val("Nose length")
    nw = 0.62 + 0.76 * val("Nose width", 56)
    mouth = -5.6 - 1.55 * val("Mouth height")
    mw = 1.74 + 1.42 * val("Lip width", 36)
    lip = 0.47 + val("Fullness", 72)
    height = 150 + 40 * val("Height")
    Y = height - 13
    face, body = Mesh(), Mesh()
    rng = np.random.default_rng(23)

    def paint(x, y):
        return 1 + brush * (
            0.032 * sin(np.floor(x * 3 + y * 1.4) * 3 + np.floor(y * 4))
            + 0.032 * rng.normal(size=x.shape)
        )

    profile = PchipInterpolator(
        [-10.9, -10.55, -9.5, -7, -4, -1, 2, 6, 9, 11, 11.95],
        [
            [0.15, 1, 5],
            [2, 3, 4],
            [3.65, 5, 2.4],
            [5.42, 6.8, 1],
            [6.7, 8.15, 0],
            [7.49, 8.8, 0],
            [7.58, 9, 0],
            [7.44, 8.9, 0],
            [6.25, 7.4, 0],
            [4, 5, 0],
            [0.12, 0.2, 0],
        ],
    )

    def shape(y):
        w, r, o = np.moveaxis(profile(y), -1, 0)
        return w * width * (1 + (jaw - 1) * g((y + 7.8) / 3)), r, o

    def sculpt(x, y):
        a = abs(x)
        return (
            1.07 * g(x / (0.85 * nw)) * g((y + 2) / 2.65)
            + 1.31 * g(x / (1.1 * nw)) * g((y - nose - 0.42) / 0.88)
            + 0.65 * g((a - 1.03 * nw) / 0.55) * g((y - nose) / 0.55)
            - 0.53 * g((a - eye) / 1.79) * g(y / 1.36)
            + 0.44 * g((a - eye) / 2.3) * g((y - 1.8) / 0.81)
            + (0.14 + val("Cheeks") * 0.51) * g((a - 4.4) / 1.74) * g((y + 2.2) / 1.7)
            + 0.86 * g(x / 2.9) * g((y - mouth) / 1.36)
            + 0.48 * g(x / 2) * g((y + 9.5) / 0.85)
            - 0.075 * age * sin(y * 10 + x * x * 0.23) * g((y - 3.95) / 1) * g(x / 4)
        )

    def front(x, y):
        w, r, o = shape(y)
        return o + r * np.maximum(0, 1 - (x / w) ** 2) ** 0.39 + sculpt(x, y)

    u, v = grid(res(168), res(132))
    t = (u - 0.5) * 2 * pi
    y = v * 22.85 - 10.9
    w, r, o = shape(y)
    x = w * sin(t)
    z = (
        o
        + r * np.sign(cos(t)) * abs(cos(t)) ** 0.78
        + sculpt(x, y) * np.clip(cos(t) * 3, 0, 1)
    )
    a = abs(x)
    blush = g((a - 4.55) / 2) * g((y + 2.4) / 1.4) + 0.52 * g(x / 1.6) * g(
        (y - nose) / 0.8
    )
    shadow = g((a - eye) / 2.15) * g((y - 0.22) / 1.66)
    crease = g((y - nose + 0.45) / 0.35) * g(x / 1.42) + 0.6 * g(
        (y - mouth + 1) / 0.48
    ) * g(x / 1.9)
    freckles = (rng.random(x.shape) < val("Freckles", 32) * 0.27) * g((y + 2.35) / 1.05)
    tint = (
        blush[..., None] * [0.08, -0.29, -0.26]
        - shadow[..., None] * [0.37, 0.53, 0.43]
        - (crease * 0.49 + freckles * 0.035)[..., None]
    )
    color = skin * (1 + tint * np.clip(z[..., None], 0, 1)) * paint(x, y)[..., None]
    # Angular highlights and cool occlusion on cheek and temple planes.
    plane = np.clip(
        1 - abs(y + 1.86 + 0.21 * (a - 4.5)) / 0.66 - abs(a - 4.65) / 2.1, 0, 1
    )
    plane = np.floor(plane * 4) / 4
    edge = np.clip((a - 4.85) / 2.5, 0, 1) * g((y + 3) / 4)
    color += (
        np.clip(z[..., None], 0, 1)
        * brush
        * (
            plane[..., None] * [0.31, 0.19, 0.13]
            - edge[..., None] * skin * [0.38, 0.25, 0.04]
        )
    )
    face.png = atlas(
        eye,
        ew,
        eh,
        tilt,
        brow,
        nose,
        nw,
        mouth,
        mw,
        0.31 + 0.61 * brush,
        val("Freckles", 32),
    )
    face.uv = (
        np.stack(
            [
                0.5 + (x + np.sign(t) * np.maximum(abs(t) - 1.27, 0) * 15) / 20,
                (12.5 - y) / 25,
            ],
            -1,
        )
        .clip(0, 1)
        .reshape(-1, 2)
    )
    face.add(x, Y + y, z, color * 1.64, "skin")
    for s in [-1, 1]:
        u, v = grid(res(68), res(30))
        t = 2 * u - 1
        x = s * (eye + t * ew)
        arc = (1 - t * t) ** 0.8
        y = tilt * t + eh * arc * (v * 1.7 - 0.73 - 0.103 * t)
        z = front(x, y) + 0.08 + 0.36 * arc * (1 - (2 * v - 1) ** 2)
        dx = x - s * (eye - 0.04) - (val("Gaze", 34) - 0.5) * ew * 1.04
        d = np.hypot(dx, y - 0.109) / ((0.68 + 0.44 * val("Iris size", 40)) * eh)
        c = np.where(
            (d < 1)[..., None],
            iris
            * (
                0.28
                + 1.23 * g((d - 0.69) / 0.22)
                - 1.07 * y
                + 0.18 * sin(33 * np.arctan2(y - 0.109, dx))
            )[..., None],
            rgb("f8dfcf") * (0.64 + 0.59 * arc - 0.28 * v**2)[..., None],
        )
        c = np.where(((d < 0.62) | ((d > 0.88) & (d < 1.04)))[..., None], ink, c)
        c = np.where((np.hypot(dx + 0.23, y - 0.36) < 0.153)[..., None], 1, c)
        c *= (1 - 0.38 * g((v - 1) / 0.25))[..., None]
        c += (0.75 * g((dx - 0.27) / 0.085) * g((y + 0.23) / 0.044))[..., None]
        face.add(x, Y + y, z, c, "eye", flip=s < 0)
        for edge in [-1, 1]:
            u, v = grid(res(48), 5)
            t = 2 * u - 1
            x = s * (eye + t * ew)
            y = tilt * t + eh * (1 - t * t) ** 0.8 * (
                (0.98 if edge > 0 else -0.73) - 0.103 * t
            )
            thick = (0.205 + 0.36 * u if edge > 0 else 0.13) * sin(pi * u) ** 0.45
            y += edge * (v - 0.15) * thick
            face.add(
                x,
                Y + y,
                front(x, y) + 0.17,
                ink if edge > 0 else rgb("66323a"),
                "eye",
                flip=s * edge < 0,
            )
        u, v = grid(res(48), 5)
        t = u * 2 - 1
        x = s * (eye + t * ew)
        y = (
            tilt * t
            + eh * (1 - t * t) ** 0.8 * (0.98 - 0.103 * t)
            + (0.19 + 0.39 * u) * sin(pi * u) ** 0.45
        )
        y += 0.083 * v * sin(pi * u)
        face.add(x, Y + y, front(x, y) + 0.075, rgb("532733"), "crease", flip=s < 0)
        y = (
            tilt * t
            + eh * (1 - t * t) ** 0.8 * (-0.73 - 0.103 * t)
            - (0.14 + 0.096 * v) * sin(pi * u)
        )
        face.add(x, Y + y, front(x, y) + 0.091, skin * 0.76, "rim", flip=s > 0)
        for j in range(4):
            u, v = grid(8, 3)
            h = 0.51 + j * 0.119
            x = s * (eye + h * ew + 0.51 * u)
            y = (
                tilt * h
                + eh * (1 - h * h) ** 0.8 * (0.98 - 0.103 * h)
                + 0.08
                + 0.36 * u * u
                + 0.12 * v * (1 - u)
            )
            face.add(x, Y + y, front(x, y) + 0.19, ink, "lash", flip=s < 0)
        # Outer lash flick and fine lower lid waterline.
        u, v = grid(res(18), 4)
        x = s * (eye + ew * (0.56 + 0.86 * u))
        y = tilt + 0.59 * eh + 0.16 * u - 0.36 * sin(pi * u) + v * 0.245 * (1 - u)
        face.add(x, Y + y, front(x, y) + 0.18, ink, "lash", flip=s < 0)
        u, v = grid(res(38), 6)
        x = s * (eye - 2.08 + 4.68 * u)
        y = (
            brow
            + 1.12 * u
            - 1.45 * np.maximum(0, (u - 0.67) * 3)
            + (0.69 + 0.32 * style)
            * (v - 0.5)
            * (1 - u**2)
            * (0.71 + 0.29 * sin(pi * u))
            + 0.12 * s * u
        )
        x += s * (0.23 * (1 - v) * g(u / 0.15) + 0.026 * sin(47 * u + v * 3))
        strands = 0.78 + 0.22 * sin(43 * u - v * 3) + 0.25 * v
        face.add(
            x,
            Y + y,
            front(x, y) + 0.11,
            (ink + [0.025, 0.008, 0.002]) * strands[..., None],
            "brow",
            flip=s < 0,
        )
        for i in range(6):
            u, v = grid(res(12), 3)
            x = s * (
                eye - 2.15 + i * 0.113 + (0.25 + 0.05 * i) * u + 0.065 * v * (1 - u)
            )
            y = brow - 0.26 + 0.62 * u + 0.13 * sin(pi * u) + 0.067 * i
            face.add(x, Y + y, front(x, y) + 0.13, ink, "brow", flip=s > 0)
        u, v = grid(res(38), 6)
        x = s * nw * (0.46 + 0.84 * u)
        y = nose - 0.24 + 0.21 * sin(u * pi) + 0.237 * (v - 0.5) * sin(pi * u)
        face.add(x, Y + y, front(x, y) + 0.055, rgb("58232a"), "nose", flip=s < 0)
    for k in [-1, 0, 1]:
        u, v = grid(res(60), res(12))
        t = u * 2 - 1
        x = mw * t
        arc = 1 - t * t
        line = mouth + 0.036 * t * t - 0.095 * cos(t * 2 * pi)
        y = line + arc * (
            0.057 * (2 * v - 1)
            if not k
            else k
            * (
                0.05
                + lip * v * (0.74 if k < 0 else 0.48 + 0.22 * g((abs(t) - 0.32) / 0.17))
            )
        )
        c = (
            rgb(["341526", "8a3a40", "c77172"][k])
            * (0.77 + 0.26 * v + 0.17 * sin(pi * v))[..., None]
        )
        if k:
            fold = np.sin(t * 38 + np.sin(t * 17) + 2 * v)
            c *= (0.74 + 0.19 * v + 0.19 * sin(pi * v) + 0.12 * fold - 0.22 * abs(t))[
                ..., None
            ]
            c += (
                (0.16 if k > 0 else 0.49)
                * g((v - 0.52 + 0.12 * fold) / 0.19)
                * g((t + 0.19) / 0.35)
            )[..., None] * [1, 0.53, 0.38]
            c += (
                0.19
                * (g((abs(t) - 0.29) / 0.18) * g((v - 0.88) / 0.12))[..., None]
                * [1, 0.48, 0.39]
            )
        face.add(
            x,
            Y + y,
            front(x, y) + 0.08 + arc * (0.49 - 0.33 * v * v if k else 0.43),
            c,
            ["seam", "upper", "lower"][k],
            flip=k < 0,
        )
    u, v = grid(res(32), res(10))
    x = 1.1 * (2 * u - 1)
    y = mouth - 0.55 + 0.51 * (2 * v - 1) * np.sqrt(1 - (x / 1.1) ** 2)
    face.add(x, Y + y, front(x, y) - 0.38, rgb("bb515d"), "tongue")
    bones = {
        "Hips": (None, [0, Y - 69, 0]),
        "Spine": ("Hips", [0, Y - 58, 0]),
        "Chest": ("Spine", [0, Y - 42, 0]),
        "Neck": ("Chest", [0, Y - 19, 0]),
        "Head": ("Neck", [0, Y - 9, 0]),
    }

    def tube(rows, color, bone="Head", n=32, m=24):
        u, v = grid(res(n), res(m))
        x, y, z, w, r = np.moveaxis(
            PchipInterpolator(np.linspace(0, 1, len(rows)), rows)(v), -1, 0
        )
        t = u * 2 * pi
        body.add(
            x + w * sin(t),
            Y + y,
            z + r * cos(t),
            color
            * paint(x + w * sin(t), y)[..., None]
            * (
                1
                - 0.49 * g((y + 9) / 4.9)
                - 0.19 * g((y + 15) / 3) * g((abs(sin(t)) - 0.68) / 0.18)
            )[..., None]
            if bone == "Neck"
            else color * paint(x + w * sin(t), y)[..., None],
            bone=bone,
            flip=rows[-1][1] < rows[0][1],
        )

    # Curved helix, concha, and inner ridge, with a closed back.
    for s in (-1, 1):
        u, v = grid(res(54), res(36))
        t = 2 * pi * u
        radius = sin(v * pi)
        y = -1 + 2.48 * radius * cos(t)
        x = (
            s
            * width
            * (7.84 + 0.21 * (y + 1) + 1.1 * radius * sin(t) * (0.93 + 0.1 * cos(t)))
        )
        rim = g((radius - 0.82) / 0.107)
        ridge = g((radius - 0.51 - 0.14 * sin(t)) / 0.113)
        z = (
            1.14
            + 1.12 * cos(v * pi)
            + np.where(v < 0.5, 0.63 * rim + 0.37 * ridge - 0.32 * g(radius / 0.47), 0)
        )
        shade = (
            0.39
            + 0.61 * rim
            + 0.31 * ridge
            + 0.12 * cos(t)
            + 0.47 * g((y + 2.84) / 0.8)
        )
        c = skin * (shade[..., None] * [1, 0.83, 0.75] + [0.06, 0.023, 0.015])
        body.add(x, Y + y, z, c, flip=s < 0)
        tube(
            [
                (s * 7.26 * width, -2.69, 1.86, 0.11, 0.14),
                (s * 7.47 * width, -1.56, 2.15, 0.35, 0.31),
                (s * 7.32 * width, -0.98, 1.99, 0.06, 0.07),
            ],
            skin * 0.74,
            n=14,
            m=10,
        )

    def torso(shoulder, waist):
        rows = np.array(
            [
                [-42, waist + 1, 8, 0],
                [-29, shoulder * 0.88, 9.5, 0],
                [-23, shoulder + 1.05, 8, 0],
                [-20, shoulder + 0.2, 7, -0.32],
                [-18, shoulder * 0.68, 6, -0.72],
                [-16, 6.7, 5.2, -0.91],
                [-14, 4.73, 4.6, -1],
                [-11, 4.35, 4.46, -0.84],
                [-6, 4.86, 5, -0.75],
            ]
        )
        profile = PchipInterpolator(rows[:, 0], rows[:, 1:])

        def shell(t, y):
            w, r, o = np.moveaxis(profile(y), -1, 0)
            x = w * sin(t)
            a = abs(x)
            collar = y + 21.82 - 0.21 * a + 0.27 * cos(a * 0.53)
            clav = g(collar / 0.45) * g((a - 6) / 7)
            tendon = g((a - 2.37 - 0.28 * (y + 16)) / 0.67) * g((y + 14) / 5)
            z = (
                o
                + r * cos(t)
                + (0.38 * clav + 0.31 * tendon - 0.31 * g(x / 1.25) * g((y + 20) / 2))
                * np.maximum(0, cos(t))
            )
            return x, z, clav, tendon, collar

        u, v = grid(res(112), res(82))
        t = (u - 0.5) * pi * 2
        y = -42 + 36 * v
        x, z, clav, tendon, collar = shell(t, y)
        shade = (
            1
            - 0.56 * g((y + 9) / 5.8)
            - 0.26 * g((collar + 0.52) / 0.54) * g((abs(x) - 6) / 6)
            + 0.21 * clav
            + 0.1 * tendon
        )
        shade -= 0.19 * g(x / 1.65) * g((y + 19) / 3) + 0.16 * g(
            (abs(x) - 3.6) / 1.5
        ) * g((y + 16) / 3)
        body.add(x, Y + y, z, skin * (shade * paint(x, y))[..., None], bone="Chest")
        for s in [-1, 1]:
            # Follow front and back over the shoulder instead of intersecting cylinders.
            u, v = grid(res(12), res(64))
            target = shoulder * 0.55 + (u - 0.5) * 2.39
            low = np.interp(target, rows[5:2:-1, 1], rows[5:2:-1, 0])
            for side in (-1, 1):
                y = -28 + (low + 28) * v
                w = profile(y)[..., 0]
                t = np.arcsin(np.minimum(1, target / w))
                t = np.where(v == 1, pi / 2, t)
                if side < 0:
                    t = pi - t
                x, z, *_ = shell(t, y)
                body.add(
                    s * (x + 0.095),
                    Y + y + 0.09 * v,
                    z + 0.095 * cos(t),
                    rgb("14131d") * (0.78 + 0.44 * sin(u * pi))[..., None],
                    bone="Chest",
                    flip=s * side < 0,
                )

    add_hair(body, settings.get("cut", "Sweep"), hair, width, Y, q, shape)
    add_body(bones, tube, skin, val, Y, torso)
    return export(
        {"Face": face, "Form": body},
        bones,
        lambda p, t: expressions(p, t, Y, eye, mouth, mw, tilt, ew, age),
        settings.get("clip"),
    )


def add_hair(body, cut, hair, width, Y, q, shape):
    if cut == "Bare":
        return
    u, v = grid(int(90 * q), int(40 * q))
    t = (u - 0.5) * 2 * pi
    line = (
        6.8
        - 6.47 * (1 - cos(t))
        - 0.59 * g((t - 0.22) / 0.128)
        + 0.29 * sin(8 * t)
        + 0.09 * sin(43 * t)
    )
    y = 11.95 - (11.95 - line) * v
    w, r, o = shape(y)
    lift = 0.12 + 0.75 * (1 - v)
    x = (w + lift) * sin(t)
    z = o + (r + lift) * np.sign(cos(t)) * abs(cos(t)) ** 0.78
    grain = sin(58 * t + 9 * v) + sin(27 * t + 6 * v)
    c = hair * (0.43 + 0.115 * grain + 0.27 * g((v - 0.95) / 0.19))[..., None]
    body.add(x, Y + y, z, c, flip=True)
    from scipy.interpolate import CubicSpline

    rng = np.random.default_rng(48)

    def unit(vec):
        return vec / np.maximum(1e-7, np.linalg.norm(vec, axis=-1, keepdims=True))

    def lock(path, radius, depth, shade, detail=False):
        phase = rng.uniform(-pi, pi)
        pts = np.array(path, float)
        p = CubicSpline(np.linspace(0, 1, len(pts)), pts, bc_type="natural")
        u, v = grid(
            max(4, round((46 if detail else 5 if radius < 0.15 else 14) * q)),
            max(10, round((38 if detail else 26) * q)),
        )
        angle = (u - 0.5) * 2 * pi
        mid = p(v)
        tangent = unit(p.derivative()(v))
        right = unit(np.cross(tangent, [0, 0, 1]))
        normal = unit(np.cross(right, tangent))
        flow = angle + 0.16 * sin(v * 5 + phase) + 0.21 * v
        strand = (
            0.5 * sin(flow * 9 + phase)
            + 0.31 * cos(flow * 17 - 2 * v)
            + 0.19 * sin(26 * flow + 2 * v)
        )
        w = (0.10 + 0.94 * np.maximum(0, sin(v * pi)) ** 0.64) * (1 - v**5)
        w *= 1 + 0.083 * strand
        xyz = (
            mid
            + right * (w * radius * sin(angle))[..., None]
            + normal * (w * depth * cos(angle))[..., None]
        )
        x, y, z = np.moveaxis(xyz, -1, 0)
        sheen = g((v - 0.31 - 0.06 * sin(flow * 2 + phase) - strand * 0.04) / 0.091)
        sheen += 0.45 * g((v - 0.72 + 0.042 * sin(flow * 4)) / 0.049)
        pigment = (
            0.56 + 0.71 * strand + 0.38 * cos(3 * flow + phase) + 2.04 * sheen
        ) * shade
        c = (
            hair * pigment[..., None]
            + np.array([0.033, 0.067, 0.094])
            * (sheen * np.maximum(0, strand + 0.39))[:, :, None]
        )
        if detail:
            band = g(
                (v - 0.36 - 0.074 * cos(3 * flow + phase) - 0.055 * strand) / 0.069
            )
            c += (np.floor(4 * band) / 4)[..., None] * [0.034, 0.069, 0.088]
            c *= np.clip(1 + 0.12 * np.sign(sin(flow * 21 + v * 3)), 0, 1.2)[..., None]
        body.add(x * width, Y + y, z, c)
        if not detail or q < 0.5:
            return
        for j in range(8):
            u, v = grid(2, max(10, int(38 * q)))
            v = 0.05 + 0.93 * v
            d = unit(p.derivative()(v))
            r = unit(np.cross(d, [0, 0, 1]))
            n = unit(np.cross(r, d))
            a = -1.38 + 0.39 * j + 0.11 * sin(v * 6 + phase) + rng.uniform(-0.12, 0.12)
            a += (u - 0.5) * rng.uniform(0.021, 0.084)
            w = (0.11 + 0.99 * np.maximum(0, sin(v * pi)) ** 0.64) * (1 - v**5)
            xyz = (
                p(v)
                + r * (w * radius * sin(a))[..., None]
                + n * (w * depth * cos(a))[..., None]
            )
            x, y, z = np.moveaxis(xyz, -1, 0)
            body.add(
                x * width,
                Y + y,
                z,
                (hair + 0.016) * shade * rng.choice([0.32, 1.7, 2.2]),
            )

    for s in [-1, 1]:
        for i in range(8):
            a = i * 0.293 + 1.14 + (0.58 if s > 0 and cut == "Sweep" else 0)
            L = (21 if cut == "Long" else 6 if cut == "Sweep" else 4) + rng.uniform(
                -2, 2
            )
            h, k = sin(a) * s, cos(a)
            lock(
                [
                    (1, 11, 0),
                    (6 * h, 9, 8 * k - 2),
                    (8.1 * h, 3, 9 * k - 1),
                    (8.2 * h, -L * 0.44, 9 * k - 2),
                    (6.4 * h + s, -L, 7 * k - 2),
                ],
                2.52,
                1.82,
                0.36 + i % 3 * 0.13,
            )
    lock(
        [(1.9, 6.5, 7.6), (2.72, 9.1, 7), (4.3, 10.6, 3.4), (5.8, 8.8, -3), (7, 2, -5)],
        2.48,
        1.9,
        0.86,
        True,
    )
    lock(
        [
            (1.9, 6.42, 7.6),
            (2.72, 7.9, 8.1),
            (5.83, 7.35, 6.82),
            (7.35, 4.1, 4.45),
            (7.56, 0.15, 1.23),
        ],
        0.62,
        0.48,
        0.92,
        True,
    )
    lock(
        [
            (1.8, 6.1, 7.7),
            (-1, 8.1, 9.65),
            (-5.4, 6.5, 9.76),
            (-6.78, 2.72, 9.11),
            (-6.35, -3.3, 8.26),
        ],
        0.47,
        0.29,
        1.1,
    )
    lock(
        [
            (1.74, 6.27, 7.73),
            (-0.54, 7.84, 8.99),
            (-4.76, 6.12, 9.16),
            (-6.61, 2.8, 8.84),
            (-6.46, -0.87, 8.56),
        ],
        0.36,
        0.27,
        0.89,
    )
    lock(
        [(2.01, 6.49, 7.82), (4.53, 6.5, 7.89), (6.38, 4.07, 6.47), (6.9, 0.36, 5.12)],
        0.34,
        0.21,
        1.24,
    )
    # Silhouette, swept fringe, then loose flyaways.
    lock(
        [(2, 7, 7), (-2, 11.9, 4), (-7, 9, 2), (-8.4, 3, 1), (-7.55, -4, 2)],
        3.1,
        2.54,
        0.64,
        True,
    )
    lock(
        [(2.7, 7.1, 7), (-1, 10.8, 8), (-6.8, 7.1, 7), (-8.1, 0.1, 5), (-7.2, -7.9, 4)],
        2.49,
        1.82,
        0.91,
        True,
    )
    lock(
        [
            (1.7, 6.9, 7.6),
            (-1.45, 9.3, 9.35),
            (-5.4, 6.1, 9.25),
            (-6.34, 0.8, 8.1),
            (-5.35, -6.6, 8.5),
            (-4.39, -10.74, 7.95),
        ],
        1.61,
        0.76,
        1.18,
        True,
    )
    lock(
        [
            (1.6, 6.4, 7.5),
            (0.1, 7.85, 9.2),
            (-3, 7.8, 10),
            (-5.37, 5, 9.4),
            (-5.9, 1.9, 8.6),
        ],
        0.31,
        0.19,
        0.81,
    )
    lock(
        [(2, 7.5, 7.7), (-0.3, 7.79, 9), (-2, 6.5, 9.85), (-3.4, 3.26, 9.88)],
        0.116,
        0.08,
        0.61,
    )
    lock(
        [(2, 7, 6), (4, 10, 3.2), (7.76, 6.5, 2.4), (7.7, 3, -1.2), (7.39, 1, -3)],
        2.53,
        2,
        0.75,
        True,
    )
    lock(
        [
            (1.5, 6.85, 7.05),
            (4.1, 8.2, 7.72),
            (6.8, 6.1, 5.8),
            (7.5, 2.3, 3.4),
            (7.54, 0.51, 1.85),
        ],
        1.24,
        1,
        1,
        True,
    )
    lock(
        [(1.6, 6.9, 7.2), (4.1, 7.2, 8.2), (6.2, 5, 7.1), (6.42, 2.75, 6.7)],
        0.22,
        0.12,
        0.61,
    )
    lock(
        [
            (1.51, 6.54, 7.01),
            (-3.28, 9.04, 9.51),
            (-6.1, 3.72, 9.46),
            (-6.37, -3, 8.92),
            (-4.65, -10.05, 7.95),
            (-4.04, -8.69, 7.42),
        ],
        0.21,
        0.135,
        0.89,
    )
    for j in range(7):
        lock(
            [
                (1.65, 6.3, 7.43),
                (-1.7, 10.7, 7.8),
                (-6.78, 8.1 + j * 0.66, 6),
                (-9.92 - j * 0.13, 5.8, 4),
                (-10 + j * 0.5, 1.6, 4),
            ],
            0.034,
            0.036,
            0.92,
        )
    lock(
        [
            (1.6, 6.3, 7.96),
            (-2.4, 8.7, 10),
            (-4.6, 4.5, 9.1),
            (-5.17, 0.35, 9.26),
            (-4.91, -3.7, 9.2),
        ],
        0.071,
        0.064,
        1.23,
    )
    for i in range(12):
        f = i / 11
        lock(
            [
                (1.72, 7, 7.41),
                (-1 - f * 3, 10 + 2 * f + sin(i), 9 - f * 5),
                (-6 - f * 3, 7 + sin(i) * 2, 9 - 5 * f),
                (-6.8 - 2 * f, -1 + cos(i), 9 - f * 6),
                (-5.5 - f * 4, -6 + 3 * sin(i), 8 - f * 6),
            ],
            rng.uniform(0.025, 0.082),
            0.046,
            rng.uniform(0.36, 1.77),
        )


def add_body(bones, tube, skin, val, Y, torso):
    shoulder = 14 + 8 * val("Shoulders")
    hip = 12 + 6 * val("Hips")
    waist = 8 + 6 * val("Waist")
    black = rgb("201e2a")
    torso(shoulder, waist)
    tube(
        [
            (0, -38, 0, waist + 2, 8),
            (0, -48, 0, waist, 7.8),
            (0, -58, 0, hip * 0.89, 9),
            (0, -66, 0, hip, 10),
        ],
        skin,
        "Spine",
    )
    tube(
        [
            (0, -26, 0, shoulder * 0.96, 10),
            (0, -32, 1, shoulder * 0.94, 12),
            (0, -38, 0, waist + 2.8, 9.2),
            (0, -40, 0, waist + 2, 9),
        ],
        black,
        "Chest",
    )
    tube(
        [
            (0, -57, 0, hip * 0.91, 9.6),
            (0, -66, -0.3, hip + 1.1, 11.2),
            (0, -73, 0, hip, 10),
            (0, -76, 0, 8, 7),
        ],
        black,
        "Hips",
    )
    for s, suffix in [(-1, "R"), (1, "L")]:
        a = shoulder
        h = hip * 0.52
        knee = (-Y - 67) / 2

        def limb(name, parent, rows, c=skin):
            key = name + suffix
            rows = [(s * x, y, z, w, r) for x, y, z, w, r in rows]
            bones[key] = (parent, [rows[0][0], Y + rows[0][1], rows[0][2]])
            tube(rows, c, key)
            return key

        arm = limb(
            "UpperArm",
            "Chest",
            [
                (a - 3, -18.25, 0, 0.01, 0.01),
                (a - 1, -19.5, 0, 4.3, 4.8),
                (a, -23, 0, 5.4, 6),
                (a + 5, -32, 0, 4.6, 5),
                (a + 11, -48, 0, 3.45, 3.5),
            ],
        )
        fore = limb(
            "Forearm",
            arm,
            [
                (a + 10, -46, 0, 3.26, 3.28),
                (a + 14, -53, 1, 4.1, 4.3),
                (a + 21, -71, 3, 2.4, 2.5),
            ],
        )
        hand = limb(
            "Hand",
            fore,
            [
                (a + 21, -70, 3, 2.16, 2.31),
                (a + 23, -76, 3, 2.5, 4),
                (a + 24, -81, 3, 1.8, 3.7),
            ],
        )
        for i in range(5):
            x = a + (21.6 if i == 4 else 24)
            y = -76 if i == 4 else -80
            z = 1.75 * i + 0.35 if i < 4 else 5.7
            tube(
                [
                    (s * x, y, z, 0.96, 1),
                    (s * (x + 1), y - 4, z, 0.85, 0.84),
                    (s * x, y - 8 + abs(1 - i), z, 0.24, 0.29),
                ],
                skin,
                hand,
                12,
                8,
            )
        thigh = limb(
            "Thigh",
            "Hips",
            [
                (h, -67, 0, hip * 0.46, 8.7),
                (h, -78, 0, hip * 0.508, 9.1),
                (h + 1, knee + 2, 2, 5.15, 5.4),
                (h + 1, knee - 2, 2, 4.6, 4.8),
            ],
        )
        tube(
            [(s * h, -66, 0, hip * 0.545, 10), (s * h, -78, 0, hip * 0.54, 9.55)],
            black,
            thigh,
        )
        shin = limb(
            "Shin",
            thigh,
            [
                (h + 1, knee + 1, 2, 4.86, 5),
                (h + 1, knee - 12, -0.5, 5.52, 6.5),
                (h + 2, -Y + 7, 0, 3, 3.4),
            ],
        )
        limb(
            "Foot",
            shin,
            [
                (h + 2, -Y + 9, 0, 3, 3.5),
                (h + 2, -Y + 4, 5, 4, 10),
                (h + 2, -Y + 0.4, 5, 4.4, 11),
                (h + 2, -Y, 5, 0.2, 0.2),
            ],
        )


def expressions(p, t, Y, eye, mouth, mw, tilt, ew, age):
    x, y, z = p.T
    y = y - Y
    a = abs(x)
    front = np.clip(z / 5, 0, 1)
    skin = t == "skin"
    lips = np.isin(t, ["upper", "lower", "seam"])
    oral = np.where(lips, 1, g(x / 3.6) * g((y - mouth) / 1.64)) * front
    low = np.where(lips, (t == "lower") * 1.0, np.clip((mouth - y) * 1.25 + 0.4, 0, 1))
    out = {}

    def add(key, w, dx=0, dy=0, dz=0):
        out[key] = np.column_stack([w * dx, w * dy, w * dz])

    jaw = front * np.clip((mouth + 0.6 - y) / 2, 0, 1)
    jaw = np.where(lips, low, jaw)
    seam = t == "seam"
    span = np.clip(1 - (x / mw) ** 2, 0, 1)
    center = mouth + 0.036 * (x / mw) ** 2 - 0.095 * cos(x / mw * 2 * pi)
    jaw[seam] = np.clip(
        (center[seam] - y[seam]) / (0.114 * span[seam] + 1e-7) + 0.5, 0, 1
    )
    jaw[lips] *= span[lips] ** 0.68
    add("jawOpen", jaw, 0, -2.2, np.where(lips, 0.08, -0.48))
    add("tongueOut", 1.0 * (t == "tongue"), 0, -0.55, 1.87)
    add("jawForward", jaw, 0, 0, 0.94)
    add("mouthClose", oral * low, 0, 0.88, 0.12)
    add(
        "mouthFunnel",
        oral,
        -0.18 * x,
        np.where(lips, 0, np.sign(y - mouth) * 0.19),
        0.79,
    )
    add("mouthPucker", oral, -0.25 * x, 0, 1.1)
    add("mouthRollLower", oral * low, 0, 0.24, -0.38)
    add("mouthRollUpper", oral * (1 - low), 0, -0.2, -0.39)
    add("mouthShrugLower", oral * low, 0, 0.52, 0.27)
    add("mouthShrugUpper", oral * (1 - low), 0, 0.41, 0.31)
    add("cheekPuff", front * g((a - 4) / 2.3) * g((y + 4.7) / 2), x * 0.11, 0, 1.15)
    wrinkle = (
        skin
        * front
        * g((y - 3.95) / 1.07)
        * sin(10 * y + x * x * 0.23)
        * (0.1 + 0.12 * age)
    )
    add("browInnerUp", front * g(x / 2.7) * g((y - 2) / 1.55), 0, 1, wrinkle * 3)
    for s, side in [(-1, "Right"), (1, "Left")]:
        mask = front * np.clip(0.5 + s * x, 0, 1)
        corner = oral * mask * np.clip(a / mw, 0, 1)
        add("jaw" + side, jaw, s * 0.85)
        add("mouth" + side, oral, s * 0.89)
        for name, dx, dy, dz in [
            ("Smile", 0.54, 1, 0.15),
            ("Frown", 0.13, -0.83, 0),
            ("Dimple", 0.39, 0.21, -0.36),
            ("Stretch", 0.86, 0.06, 0),
            ("Press", -0.1, 0.08, -0.31),
        ]:
            add("mouth" + name + side, corner, s * dx, dy, dz)
        add("mouthLowerDown" + side, oral * low * mask, 0, -0.82, 0.08)
        add("mouthUpperUp" + side, oral * (1 - low) * mask, 0, 0.66, 0.15)
        add(
            "noseSneer" + side,
            mask * g((a - 1.35) / 1.1) * g((y + 3.8) / 1.23),
            s * 0.29,
            0.53,
            0.21,
        )
        add(
            "cheekSquint" + side,
            mask * g((a - 4.5) / 1.9) * g((y + 1.85) / 1.22),
            0,
            0.51,
            0.35,
        )
        brow = mask * np.where(
            t == "brow", 1, g((y - 2.18) / 1.03) * g((a - eye) / 2.66)
        )
        add("browDown" + side, brow, -s * 0.26, -0.7, 0.09)
        add("browOuterUp" + side, brow * np.clip((a - 1) / 3, 0, 1), 0, 1, wrinkle * 7)
        lid = mask * (t == "eye")
        off = y - tilt * (a - eye) / ew
        add(
            "eyeBlink" + side, lid + mask * (t == "lash") * 0.87, 0, -off * 0.986, -0.02
        )
        add("eyeSquint" + side, lid, 0, -off * 0.57 + 0.14)
        add("eyeWide" + side, lid, 0, 0.46 * off, 0.05)
        for name, dx, dy in [
            ("In", -s * 0.55, 0),
            ("Out", s * 0.55, 0),
            ("Up", 0, 0.32),
            ("Down", 0, -0.32),
        ]:
            add(
                "eyeLook" + name + side,
                lid * g(((a - eye) / ew) ** 3) * g((off / 0.93) ** 4),
                dx,
                dy,
            )
    return out
