import numpy as np
from numpy import cos, exp, pi, sin
from scipy.interpolate import PchipInterpolator

from mesh import Mesh, export, grid, rgb


def g(x):
    return exp(-x * x)


def build(settings, lod=0):
    q = [1, 0.67, 0.43][lod]

    def res(n):
        return max(4, round(n * q))

    def val(key, default=50):
        return np.clip(float(settings.get(key, default)), 0, 100) / 100

    skin = rgb(settings.get("skin", "ce896d"))
    hair = rgb(settings.get("hair", "73243c"))
    iris = rgb(settings.get("iris", "51bfae"))
    ink = rgb("211321")
    style = val("Stylize", 76)
    brush = val("Brushwork", 64)
    age = val("Wrinkles", 20)
    width = 0.84 + 0.32 * val("Width")
    jaw = 0.72 + 0.56 * val("Jaw", 43)
    eye = 2.45 + 1.3 * val("Spacing")
    ew = (1.22 + 0.65 * style) * (0.72 + 0.56 * val("Eye size"))
    eh = (0.53 + 0.39 * style) * (0.75 + 0.5 * val("Openness"))
    tilt = val("Tilt", 65) * 0.62 - 0.22
    brow = 1.47 + 1.1 * val("Brow height")
    nose = -3 - 1.8 * val("Nose length")
    nw = 0.62 + 0.76 * val("Nose width")
    mouth = -5.6 - 1.55 * val("Mouth height")
    mw = 1.74 + 1.42 * val("Lip width")
    lip = 0.47 + val("Fullness", 58)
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
            1.36 * g(x / (0.85 * nw)) * g((y + 2) / 2.65)
            + 2.05 * g(x / (1.1 * nw)) * g((y - nose - 0.42) / 0.88)
            + 0.82 * g((a - 1.03 * nw) / 0.55) * g((y - nose) / 0.55)
            - 0.68 * g((a - eye) / 1.79) * g(y / 1.36)
            + 0.44 * g((a - eye) / 2.3) * g((y - 1.8) / 0.81)
            + (0.25 + val("Cheeks") * 0.86) * g((a - 4.4) / 1.74) * g((y + 2.2) / 1.7)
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
    blush = g((a - 4.55) / 2) * g((y + 2.4) / 1.4) + 0.74 * g(x / 1.6) * g(
        (y - nose) / 0.8
    )
    shadow = g((a - eye) / 2.15) * g((y - 0.22) / 1.66)
    crease = g((y - nose + 0.45) / 0.35) * g(x / 1.42) + 0.6 * g(
        (y - mouth + 1) / 0.48
    ) * g(x / 1.9)
    freckles = (rng.random(x.shape) < val("Freckles", 32) * 0.27) * g((y + 2.35) / 1.05)
    tint = (
        blush[..., None] * [0.08, -0.39, -0.36]
        - shadow[..., None] * [0.55, 0.69, 0.54]
        - (crease * 0.49 + freckles * 0.32)[..., None]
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
    face.add(x, Y + y, z, color, "skin")
    for s in [-1, 1]:
        u, v = grid(res(68), res(30))
        t = 2 * u - 1
        x = s * (eye + t * ew)
        arc = (1 - t * t) ** 0.8
        y = tilt * t + eh * arc * (v * 1.7 - 0.72)
        z = front(x, y) + 0.08 + 0.77 * arc * (1 - (2 * v - 1) ** 2)
        d = np.hypot(abs(x) - eye + 0.085, y - 0.06) / (1.04 * eh)
        c = np.where(
            (d < 1)[..., None],
            iris * (0.32 + 0.94 * g((d - 0.69) / 0.22) - 0.33 * y)[..., None],
            rgb("f8dfcf") * (0.65 + 0.36 * arc - 0.24 * v)[..., None],
        )
        c = np.where(((d < 0.46) | ((d > 0.88) & (d < 1.04)))[..., None], ink, c)
        c = np.where(
            (np.hypot(x - s * (eye - 0.085) + 0.23, y - 0.36) < 0.153)[..., None], 1, c
        )
        face.add(x, Y + y, z, c, "eye", flip=s < 0)
        for edge in [-1, 1]:
            u, v = grid(res(48), 5)
            t = 2 * u - 1
            x = s * (eye + t * ew)
            y = tilt * t + eh * (1 - t * t) ** 0.8 * (0.98 if edge > 0 else -0.72)
            thick = (0.105 + 0.28 * u if edge > 0 else 0.056) * sin(pi * u) ** 0.45
            y += edge * (v - 0.15) * thick
            face.add(
                x,
                Y + y,
                front(x, y) + 0.13,
                ink if edge > 0 else rgb("66323a"),
                "eye",
                flip=s * edge < 0,
            )
        u, v = grid(res(38), 6)
        x = s * (eye - 1.82 + 4.14 * u)
        y = (
            brow
            + 0.58 * u
            - 0.89 * np.maximum(0, (u - 0.67) * 3)
            + (0.62 + 0.25 * style)
            * (v - 0.5)
            * (1 - u**2)
            * (0.65 + 0.35 * sin(pi * u))
        )
        face.add(x, Y + y, front(x, y) + 0.11, ink + 0.11 * hair, "brow", flip=s < 0)
        x = s * nw * (0.46 + 0.84 * u)
        y = nose - 0.24 + 0.14 * sin(u * pi) + 0.185 * (v - 0.5) * sin(pi * u)
        face.add(x, Y + y, front(x, y) + 0.055, rgb("58232a"), "nose", flip=s < 0)
    for k in [-1, 0, 1]:
        u, v = grid(res(60), res(12))
        t = u * 2 - 1
        x = mw * t
        arc = 1 - t * t
        line = mouth + 0.12 * t * t - 0.063 * cos(t * 2 * pi)
        y = line + arc * (
            0.057 * (2 * v - 1)
            if not k
            else k
            * (
                0.05
                + lip * v * (0.62 if k < 0 else 0.47 + 0.22 * g((abs(t) - 0.32) / 0.17))
            )
        )
        c = (
            rgb(["30101f", "963448", "ce5963"][k])
            * (0.77 + 0.26 * v + 0.17 * sin(pi * v))[..., None]
        )
        face.add(
            x,
            Y + y,
            front(x, y) + 0.08 + arc * (0.61 - 0.47 * v * v if k else 0.43),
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
            color * paint(x + w * sin(t), y)[..., None],
            bone=bone,
            flip=rows[-1][1] < rows[0][1],
        )

    for s in (-1, 1):
        tube(
            [
                (s * 7 * width, -4, 0, 0.1, 0.2),
                (s * 7.53 * width, -2, 0, 1, 1.12),
                (s * 7.72 * width, 0.9, -0.3, 1, 1.12),
                (s * 7.4 * width, 1.6, 0, 0.1, 0.2),
            ],
            skin * 0.9,
        )
        tube(
            [
                (s * 7.64 * width, -2, 1, 0.06, 0.06),
                (s * 7.85 * width, -0.55, 1, 0.47, 0.32),
                (s * 7.73 * width, 0.65, 1, 0.13, 0.1),
            ],
            skin * 0.39,
        )
    add_hair(body, settings.get("cut", "Sweep"), hair, width, Y, q)
    add_body(bones, tube, skin, val, Y)
    return export(
        {"Face": face, "Form": body},
        bones,
        lambda p, t: expressions(p, t, Y, eye, mouth, mw, tilt, ew, age),
        settings.get("clip"),
    )


def add_hair(body, cut, hair, width, Y, q):
    if cut == "Bare":
        return
    u, v = grid(int(90 * q), int(40 * q))
    t = (u - 0.5) * 2 * pi
    phi = 0.001 + v * (1.66 - 0.66 * cos(t))
    x = 8.42 * width * sin(t) * sin(phi)
    y = 13.3 * cos(phi)
    z = 10.4 * cos(t) * sin(phi) - 0.44
    c = hair * (0.54 + 0.14 * sin(37 * t + phi) + 0.18 * sin(13 * t))[..., None]
    body.add(x, Y + y, z, c)

    def lock(path, r, shade):
        u, v = grid(max(6, int(14 * q)), int(32 * q))
        p = PchipInterpolator(np.linspace(0, 1, len(path)), path)
        mid = p(v)
        tangent = p.derivative()(v)

        def unit(vec):
            return vec / np.maximum(1e-7, np.linalg.norm(vec, axis=2, keepdims=True))

        right = unit(np.cross(tangent, [0, 0, 1]))
        normal = unit(np.cross(right, tangent))
        a = u * 2 * pi
        rad = r * (0.11 + sin(pi * v) ** 0.71) * (1 - v**4)
        xyz = (
            mid
            + right * (rad * cos(a))[..., None]
            + normal * (0.62 * rad * sin(a))[..., None]
        )
        x, y, z = np.moveaxis(xyz, -1, 0)
        light = (
            0.78
            + 0.33 * sin(a * 3 + v * 2)
            + 0.21 * cos(a * 7)
            + 0.76 * g((v - 0.42 + 0.06 * cos(a * 4)) / 0.073)
            + 0.56 * g((u - 0.29) / 0.046)
        ) * shade
        body.add(
            x * width, Y + y, z, hair * light[..., None] + 0.012 * light[..., None]
        )
        # Fine painted streak following the front-facing ridge of each lock.
        u, v = grid(3, int(23 * q))
        v = 0.17 + 0.69 * v
        mid = p(v)
        tangent = p.derivative()(v)
        right = unit(np.cross(tangent, [0, 0, 1]))
        normal = unit(np.cross(right, tangent))
        a = (
            pi * 0.48
            + 0.21 * sin(v * 5)
            + 0.11 * (2 * u - 1) * sin((v - 0.17) * pi / 0.69)
        )
        rad = r * (0.11 + sin(pi * v) ** 0.71) * (1 - v**4)
        xyz = (
            mid
            + right * (rad * cos(a))[..., None]
            + normal * (0.637 * rad * sin(a))[..., None]
        )
        x, y, z = np.moveaxis(xyz, -1, 0)
        body.add(
            x * width,
            Y + y,
            z,
            (hair + 0.022) * (shade * (1.45 + 0.78 * g((v - 0.42) / 0.09)))[..., None],
        )

    for s in [-1, 1]:
        for i in range(10):
            a = i * 0.237 + 1.01
            L = (21 if cut == "Long" else 8 if cut == "Sweep" else 4) + 2 * sin(i * 4)
            h = sin(a) * s
            k = cos(a)
            lock(
                [
                    (1, 12, -1),
                    (7 * h, 9, 8 * k - 1),
                    (8.2 * h, 3, 9.6 * k - 1),
                    (8.6 * h, -L * 0.38, 9 * k - 1),
                    (7.9 * h + s, -L, 7 * k - 1),
                ],
                1.74,
                0.58 + i % 3 * 0.19,
            )
    for i in range(7):
        j = i / 6
        lock(
            [
                (3 - j, 10, 4 - j * 6),
                (1 - j * 3, 11 + j * 2, 7 - j * 4),
                (-3 - j * 3, 6.4 + j * 4, 10 - j * 4),
                (-6.5 - j * 2, 3 + j * 3, 7.6 - j * 5),
                (-5.75 - j * 3, -6 + j * 7, 7 - j * 6),
            ],
            1.32 + 0.53 * j,
            1.65 - 0.73 * j,
        )
    for i in range(5):
        lock(
            [
                (2, 10, 4 - i),
                (4, 10 + i * 0.39, 7 - i),
                (6 + i * 0.45, 6, 7 - i * 1.4),
                (7 + i * 0.5, -3 + i, 4 - i),
            ],
            1.14,
            1.2 - i * 0.13,
        )


def add_body(bones, tube, skin, val, Y):
    shoulder = 14 + 8 * val("Shoulders")
    hip = 12 + 6 * val("Hips")
    waist = 8 + 6 * val("Waist")
    black = rgb("201e2a")
    tube([(0, -6, -1, 4.4, 5), (0, -15, -1, 4.55, 5), (0, -20, -1, 7, 6)], skin, "Neck")
    tube(
        [
            (0, -16, -1, 4.8, 5),
            (0, -19, -1, shoulder * 0.91, 6),
            (0, -22, 0, shoulder + 1, 8),
            (0, -29, 0, shoulder * 0.88, 9.5),
            (0, -42, 0, waist + 1, 8),
        ],
        skin,
        "Chest",
    )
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

        tube(
            [
                (s * a * 0.51, -17.45, -1, 1.37, 6.2),
                (s * a * 0.55, -23, 0, 1.45, 8.65),
                (s * a * 0.55, -29, 0, 1.4, 9),
            ],
            black,
            "Chest",
        )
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
    center = mouth + 0.12 * (x / mw) ** 2 - 0.063 * cos(x / mw * 2 * pi)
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
        add("eyeBlink" + side, lid, 0, -off * 0.986, -0.02)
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
