import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (s) => document.querySelector(s),
  icons = () => lucide.createIcons();
const defaults = {
  fixed: true,
  Stylize: 95,
  Width: 50,
  Jaw: 46,
  Cheeks: 50,
  "Eye size": 50,
  Gaze: 37,
  "Iris size": 57,
  Spacing: 50,
  Openness: 50,
  Tilt: 65,
  "Brow height": 50,
  "Nose width": 56,
  "Nose length": 50,
  "Lip width": 36,
  "Mouth height": 50,
  Fullness: 72,
  Height: 50,
  Shoulders: 50,
  Waist: 50,
  Hips: 50,
  Brushwork: 64,
  Freckles: 32,
  Wrinkles: 20,
  skin: "eab39d",
  hair: "a41a47",
  iris: "4d8cb4",
  cut: "Bare",
  lod: 0,
};
const features = await fetch("/features", {
  method: "POST",
  headers: { "X-Studio": "1" },
  body: "{}",
})
  .then((r) => r.json())
  .catch(() => ({}));
if (features.fit) defaults["Surface fit"] = 0;
if (features.overlay) {
  const compare = document.createElement("button");
  compare.textContent = "Overlay";
  compare.title = "Compare the default head and surface fit with Meshy";
  compare.onclick = () => window.open("/overlay.html", "_blank", "noopener");
  $("#undo").before(compare);
}
let cfg = { ...defaults },
  page = "Face",
  history = [],
  future = [],
  weights = {},
  full = false,
  model,
  face,
  spinning = false,
  reel = false,
  wire = false,
  busy = false,
  dirty = false,
  bytes;
let mixer,
  action,
  loaded = false,
  testing = false;
if (
  features.fit &&
  new URLSearchParams(location.search).get("surface") === "100"
)
  cfg["Surface fit"] = 100;
const scene = new T.Scene(),
  cam = new T.PerspectiveCamera(30, 1, 0.01, 50),
  renderer = new T.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
const box = $("#viewport");
box.append(renderer.domElement);
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.65));
const controls = new OrbitControls(cam, renderer.domElement);
controls.minDistance = 0.29;
controls.maxDistance = 6;
const key = new T.DirectionalLight(0xffe9e9, 1.93),
  rim = new T.DirectionalLight(0xb1c4ff, 2.85);
key.position.set(-4, 6, 5);
rim.position.set(3, 2, -3);
scene.add(key, rim, new T.HemisphereLight(0xfff6ee, 0xecc8de, 1.89));
new ResizeObserver(() => {
  cam.aspect = box.clientWidth / box.clientHeight;
  cam.updateProjectionMatrix();
  renderer.setSize(box.clientWidth, box.clientHeight);
}).observe(box);
function focus(front = false) {
  const h = (cfg.fixed ? 1.479 : 1.5) + 0.004 * cfg.Height;
  controls.target.set(0, full ? h * 0.45 : h - 0.154, 0);
  cam.position
    .copy(controls.target)
    .add(
      new T.Vector3(front ? 0 : 0.126, 0.012, 1).multiplyScalar(
        full ? h * 2.37 : 0.848,
      ),
    );
  controls.update();
  $("#portrait").classList.toggle("active", !full);
  $("#full").classList.toggle("active", full);
}
let clay = false,
  checker = false;
const grid = new T.DataTexture(
  new Uint8Array([
    90, 90, 90, 255, 212, 212, 212, 255, 212, 212, 212, 255, 90, 90, 90, 255,
  ]),
  2,
  2,
);
grid.wrapS = grid.wrapT = T.RepeatWrapping;
grid.repeat.set(48, 48);
grid.needsUpdate = true;
$("#checker").onclick = () => {
  checker = !checker;
  $("#checker").classList.toggle("active", checker);
  model?.traverse(materialView);
};
// Both triangle halves are emitted in matching order by the fixed exporter.
function addCage(mesh) {
  const src = mesh.geometry,
    g = new T.BufferGeometry(),
    ix = src.index.array;
  const edges = new Uint32Array((ix.length / 6) * 8);
  for (let i = 0, k = 0; i < ix.length / 2; i += 3) {
    const a = ix[i],
      b = ix[i + 1],
      c = ix[i + 2],
      d = ix[i + ix.length / 2 + 2];
    edges.set([a, b, b, c, c, d, d, a], k);
    k += 8;
  }
  g.setIndex(new T.BufferAttribute(edges, 1));
  for (const attr of ["position", "skinIndex", "skinWeight"])
    g.setAttribute(attr, src.attributes[attr]);
  g.morphAttributes.position = src.morphAttributes.position;
  g.morphTargetsRelative = src.morphTargetsRelative;
  const lines = new T.LineSegments(
    g,
    new T.LineBasicMaterial({
      color: 0x211b29,
      transparent: true,
      opacity: 0.58,
      depthWrite: false,
    }),
  );
  for (const key of [
    "isSkinnedMesh",
    "skeleton",
    "bindMatrix",
    "bindMatrixInverse",
    "morphTargetInfluences",
  ])
    lines[key] = mesh[key];
  lines.frustumCulled = false;
  lines.visible = wire;
  lines.name = "CageEdges";
  mesh.add(lines);
  mesh.material.polygonOffset = true;
  mesh.material.polygonOffsetFactor = 1;
  mesh.material.polygonOffsetUnits = 1;
}
function materialView(o) {
  if (!o.isMesh) return;
  if (o.name === "Brows") o.visible = !checker && !wire;
  else if (cfg.fixed && o.name !== "Face") {
    o.visible = !checker && !wire && !(clay && o.material.alphaTest > 0);
    return;
  }
  if (o.name === "Brush_cards" || o.material.alphaTest > 0) {
    o.visible = !clay;
    return;
  }
  const mat = o.material;
  if (!mat.userData.original)
    mat.userData.original = { map: mat.map, colors: mat.vertexColors };
  mat.map = checker ? grid : clay ? null : mat.userData.original.map;
  mat.vertexColors = !checker && !clay && mat.userData.original.colors;
  mat.color.set(clay && !checker ? 0xb7b5b0 : 0xffffff);
  mat.flatShading = clay && !checker;
  mat.needsUpdate = true;
}
$("#clay").onclick = () => {
  clay = !clay;
  $("#clay").classList.toggle("active", clay);
  model?.traverse(materialView);
};
$("#base").onchange = (e) => {
  const fixed = e.target.value === "fixed";
  checkpoint();
  update({ ...cfg, fixed, lod: 0 });
};
function status(s) {
  $("#status").textContent = s;
}
async function post(route, data) {
  const r = await fetch("/" + route, {
    method: "POST",
    headers: { "X-Studio": "1" },
    body: data,
  });
  if (!r.ok)
    throw Error(
      route === "fit"
        ? "Check the portrait and try again."
        : "Check settings or CSV columns and timing.",
    );
  return r;
}
async function refresh() {
  dirty = true;
  if (busy) return;
  busy = true;
  $("#export").disabled = true;
  try {
    while (dirty) {
      dirty = false;
      status("Sculpting…");
      const next = await (
        await post("model", JSON.stringify(cfg))
      ).arrayBuffer();
      const gltf = await new GLTFLoader().parseAsync(next, "");
      if (model) {
        scene.remove(model);
        model.traverse((o) => {
          o.geometry?.dispose();
          (o.material?.userData.original?.map || o.material?.map)?.dispose();
          o.skeleton?.dispose();
          o.material?.dispose();
        });
      }
      model = gltf.scene;
      bytes = next;
      scene.add(model);
      face = model.getObjectByName("Face");
      const brows = model.getObjectByName("Brows");
      if (brows) brows.morphTargetInfluences = face.morphTargetInfluences;
      $("#obj").hidden = !cfg.fixed;
      if (cfg.fixed && face.geometry.index.count % 6 === 0) addCage(face);
      mixer = new T.AnimationMixer(model);
      action = gltf.animations.length
        ? mixer.clipAction(gltf.animations[0])
        : null;
      if (action && loaded) action.play();
      else loaded = false;
      let tris = 0;
      model.traverse((o) => {
        if (o.isMesh) {
          o.material.wireframe = wire && !cfg.fixed;
          materialView(o);
          tris += o.geometry.index.count / 3;
        }
      });
      $("#tris").textContent = tris.toLocaleString("en-US") + " tris";
      if (page === "Motion") panel();
      status("");
    }
    $("#export").disabled = false;
  } catch (e) {
    status(e.message);
    console.error(e);
  } finally {
    busy = false;
  }
}
function checkpoint() {
  history.push({ ...cfg });
  future = [];
  buttons();
}
function buttons() {
  $("#undo").disabled = !history.length;
  $("#redo").disabled = !future.length;
  $("#lod").value = cfg.lod;
  $("#lod").hidden = cfg.fixed;
  $("#base").value = cfg.fixed ? "fixed" : "legacy";
}
function update(c) {
  cfg = c;
  buttons();
  panel();
  focus();
  refresh();
}
$("#undo").onclick = () => {
  future.push(cfg);
  update(history.pop());
};
$("#redo").onclick = () => {
  history.push(cfg);
  update(future.pop());
};
$("#reset").onclick = () => {
  checkpoint();
  pose("Neutral");
  update({ ...defaults });
};
$("#random").onclick = () => {
  checkpoint();
  for (let k in defaults)
    if (typeof defaults[k] === "number" && k !== "lod" && k !== "Surface fit")
      cfg[k] = Math.round(14 + 72 * Math.random());
  for (let k in colors)
    cfg[k] = colors[k][Math.floor(Math.random() * colors[k].length)];
  update(cfg);
};
$("#lod").onchange = (e) => {
  const lod = +e.target.value;
  checkpoint();
  cfg.lod = lod;
  buttons();
  refresh();
};
const colors = {
  skin: ["f5c5a7", "e9b59e", "b97652", "965737", "673e33", "462e29"],
  hair: ["241c2e", "a41a47", "bd5328", "dcb574", "254b60", "7260a2"],
  iris: ["4d8cb4", "567899", "98a151", "b47b41", "613923", "9574db"],
};
const tabs = {
  Face: "scan-face",
  Body: "person-standing",
  Hair: "wind",
  Paint: "palette",
  Motion: "drama",
};
const groups = {
  Face: {
    Structure: [
      "Stylize",
      "Width",
      "Jaw",
      "Cheeks",
      ...(features.fit ? ["Surface fit"] : []),
    ],
    Eyes: [
      "Eye size",
      "Spacing",
      "Gaze",
      "Iris size",
      "Openness",
      "Tilt",
      "Brow height",
    ],
    Nose: ["Nose width", "Nose length"],
    Mouth: ["Lip width", "Fullness", "Mouth height"],
  },
  Body: { Proportions: ["Height", "Shoulders", "Waist", "Hips"] },
  Paint: { Surface: ["Brushwork", "Freckles", "Wrinkles"] },
};
function sliders(names, motion = false) {
  return names
    .map((k) => {
      let value = motion ? Math.round(100 * (weights[k] || 0)) : cfg[k];
      return `<label><div class="row">${k.replace(/([a-z])([A-Z])/g, "$1 $2")}<span>${value}</span></div><input data-key="${k}" type="range" min="0" max="100" value="${value}" style="--v:${value}%"></label>`;
    })
    .join("");
}
function palette(k) {
  return (
    "<h3>" +
    k.toUpperCase() +
    '</h3><div class="choices">' +
    colors[k]
      .map(
        (c) =>
          `<button aria-label="${k} ${c}" class="swatch ${cfg[k] === c ? "active" : ""}" style="background:#${c}" data-color="${k}" data-choice="${c}"></button>`,
      )
      .join("") +
    `<input type="color" aria-label="Custom ${k}" data-color="${k}" value="#${cfg[k]}"></div>`
  );
}
function panel() {
  $("nav").innerHTML = Object.entries(tabs)
    .map(
      ([k, i]) =>
        `<button class="${page === k ? "active" : ""}"><i data-lucide="${i}"></i>${k}</button>`,
    )
    .join("");
  document.querySelectorAll("nav button").forEach(
    (b) =>
      (b.onclick = () => {
        page = b.textContent;
        full = page === "Body";
        focus();
        panel();
        $("#panel").scrollTop = 0;
      }),
  );
  let h =
    "<h1>" +
    {
      Face: "Face sculpt",
      Body: "Body shape",
      Hair: "Hair studio",
      Paint: "Skin & paint",
      Motion: "Blendshapes",
    }[page] +
    "</h1>";
  if (page === "Face")
    h +=
      '<button id="fit"><i data-lucide="image-plus"></i>Fit from portrait</button>';
  if (page === "Paint") h += palette("skin") + palette("iris");
  if (page === "Hair")
    h +=
      '<div class="choices">' +
      ["Sweep", "Bob", "Long", "Bare"]
        .map(
          (k) =>
            `<button data-cut="${k}" class="${k === cfg.cut ? "active" : ""}">${k}</button>`,
        )
        .join("") +
      "</div>" +
      palette("hair");
  if (page === "Motion" && face)
    h +=
      '<div class="choices"><button id="capture">Import CSV</button><button id="rig">Test rig</button></div>' +
      (action
        ? '<p><button id="clipPlay">Play / stop clip</button><button id="clearClip">Remove clip</button></p>'
        : "") +
      '<h3>PERFORMANCE LIBRARY</h3><select id="library"><option value="">Choose a pose…</option>' +
      Object.keys(library)
        .map((k) => "<option>" + k + "</option>")
        .join("") +
      '</select><h3>FACIAL CHANNELS</h3><button id="fit">Clear expression</button><p>Preview individual channels. GLB includes all targets and any imported clip.</p>' +
      sliders(Object.keys(face.morphTargetDictionary).sort(), true);
  for (let [key, names] of Object.entries(groups[page] || {}))
    h += "<h3>" + key.toUpperCase() + "</h3>" + sliders(names);
  $("#panel").innerHTML = h;
  icons();
  if ($("#capture")) {
    $("#library").onchange = (e) => {
      if (e.target.value) pose(e.target.value);
    };
    $("#rig").classList.toggle("active", testing);
    $("#rig").onclick = () => {
      $("#rig").classList.toggle("active", (testing = !testing));
      full = testing;
      focus();
    };
    $("#capture").onclick = () =>
      pick(".csv", async (f) => {
        const clip = await f.text();
        status("Checking channels…");
        await post("validate", clip);
        checkpoint();
        stop();
        loaded = true;
        cfg.clip = clip;
        refresh();
      });
    if (action) {
      $("#clipPlay").onclick = () => {
        if (loaded) stop();
        else {
          stop();
          loaded = true;
          action.play();
        }
      };
      $("#clearClip").onclick = () => {
        checkpoint();
        stop();
        delete cfg.clip;
        refresh();
      };
    }
  }
  if ($("#fit"))
    $("#fit").onclick = () =>
      page === "Motion"
        ? pose("Neutral")
        : pick("image/*", async (f) => {
            status("Measuring landmarks…");
            const result = await (await post("fit", f)).json();
            checkpoint();
            update({ ...cfg, ...result });
          });
  document.querySelectorAll("[data-cut]").forEach(
    (b) =>
      (b.onclick = () => {
        checkpoint();
        cfg.cut = b.dataset.cut;
        panel();
        refresh();
      }),
  );
  document.querySelectorAll("[data-color]").forEach(
    (b) =>
      (b[b.tagName === "INPUT" ? "onchange" : "onclick"] = () => {
        checkpoint();
        cfg[b.dataset.color] = b.dataset.choice || b.value.slice(1);
        panel();
        refresh();
      }),
  );
  document.querySelectorAll("[data-key]").forEach((b) => {
    let started = false;
    b.oninput = () => {
      const k = b.dataset.key;
      b.style.setProperty("--v", b.value + "%");
      b.previousElementSibling.lastChild.textContent = b.value;
      if (page === "Motion") {
        stop();
        weights[k] = b.value / 100;
        highlight("");
        return;
      }
      if (!started) {
        checkpoint();
        started = true;
      }
      cfg[k] = +b.value;
      if (k === "Height") focus();
      refresh();
    };
    b.onchange = () => (started = false);
  });
}
const poses = {
  Neutral: ["meh", {}],
  Joy: [
    "smile",
    { mouthSmile: 1, eyeSquint: 0.45, cheekSquint: 0.8, jawOpen: 0.18 },
  ],
  Anger: [
    "angry",
    { browDown: 1, mouthFrown: 0.62, noseSneer: 0.72, eyeSquint: 0.42 },
  ],
  Sorrow: ["frown", { mouthFrown: 1, browInnerUp: 1, eyeSquint: 0.33 }],
  Shock: [
    "circle-alert",
    {
      jawOpen: 0.78,
      mouthFunnel: 0.63,
      browOuterUp: 1,
      browInnerUp: 1,
      eyeWide: 0.78,
    },
  ],
  Wink: [
    "smile-plus",
    { eyeBlinkLeft: 1, mouthSmileLeft: 0.92, browOuterUpRight: 0.85 },
  ],
};
const library = {
  Laugh: {
    jawOpen: 0.69,
    mouthSmile: 1,
    eyeSquint: 0.88,
    cheekSquint: 0.76,
    browOuterUp: 0.5,
  },
  Smirk: {
    mouthSmileRight: 0.86,
    mouthDimpleLeft: 0.55,
    browOuterUpRight: 0.82,
    eyeSquintRight: 0.4,
  },
  Doubt: {
    browDownRight: 0.63,
    browOuterUpLeft: 1,
    mouthLeft: 0.4,
    mouthFrownLeft: 0.28,
  },
  Fear: {
    browInnerUp: 1,
    eyeWide: 0.71,
    mouthStretch: 0.65,
    jawOpen: 0.31,
    mouthFrown: 0.33,
  },
  Fury: {
    browDown: 1,
    eyeWide: 0.46,
    noseSneer: 0.98,
    mouthUpperUp: 0.49,
    jawOpen: 0.53,
  },
  Disgust: {
    noseSneer: 1,
    mouthUpperUpLeft: 0.68,
    eyeSquintLeft: 0.82,
    browDown: 0.52,
  },
  Pout: { mouthPucker: 0.93, browInnerUp: 0.81, mouthShrugLower: 0.65 },
  Exhausted: {
    eyeBlink: 0.68,
    browInnerUp: 0.41,
    jawOpen: 0.21,
    mouthFrown: 0.39,
  },
  Sleep: { eyeBlink: 1, mouthSmile: 0.12 },
  Focus: { eyeSquint: 0.57, browDown: 0.48, mouthPress: 0.45 },
  Mischief: {
    mouthSmileLeft: 0.97,
    browOuterUpLeft: 0.8,
    eyeSquintRight: 0.62,
    eyeLookInRight: 0.36,
    eyeLookOutLeft: 0.36,
  },
  Defiance: {
    jawForward: 0.59,
    browDown: 0.79,
    mouthShrugLower: 0.48,
    mouthFrown: 0.46,
  },
  Awe: {
    browOuterUp: 0.76,
    browInnerUp: 0.8,
    jawOpen: 0.44,
    mouthFunnel: 0.78,
    eyeWide: 0.37,
  },
  Concern: {
    browInnerUp: 0.77,
    browDownLeft: 0.29,
    mouthFrown: 0.57,
    mouthRight: 0.32,
  },
  Blink: { eyeBlink: 1 },
  Squint: { eyeSquint: 1, cheekSquint: 0.57 },
  Ah: { jawOpen: 0.74, mouthLowerDown: 0.12 },
  Ee: { mouthStretch: 0.82, jawOpen: 0.17 },
  Oh: { mouthFunnel: 1, jawOpen: 0.5 },
  Oo: { mouthPucker: 0.92, jawOpen: 0.18 },
};
function highlight(k) {
  document
    .querySelectorAll("#poses button")
    .forEach((b) => b.classList.toggle("active", b.textContent === k));
}
function stop() {
  loaded = false;
  action?.stop();
  reel = false;
  $("#play").classList.remove("active");
}
function pose(k, auto = false) {
  if (!auto) stop();
  weights = {};
  for (let [name, v] of Object.entries(library[k] || poses[k][1])) {
    if (face && !(name in face.morphTargetDictionary)) {
      weights[name + "Left"] = v;
      weights[name + "Right"] = v;
    } else weights[name] = v;
  }
  highlight(k);
  if (page === "Motion") panel();
}
for (const [k, [icon]] of Object.entries(poses)) {
  let b = document.createElement("button");
  b.innerHTML = '<i data-lucide="' + icon + '"></i>' + k;
  b.onclick = () => pose(k);
  $("#poses").append(b);
}
let last = -1;
$("#play").onclick = () => {
  if (loaded) stop();
  reel = !reel;
  $("#play").classList.toggle("active", reel);
  last = -1;
};
$("#portrait").onclick = () => {
  full = false;
  focus();
};
$("#full").onclick = () => {
  full = true;
  focus();
};
$("#center").onclick = () => focus(true);
$("#spin").onclick = () => {
  controls.autoRotate = spinning = !spinning;
  $("#spin").classList.toggle("active", spinning);
};
$("#wire").onclick = () => {
  wire = !wire;
  $("#wire").classList.toggle("active", wire);
  model?.traverse((o) => {
    if (o.name === "CageEdges") o.visible = wire;
    if (o.isMesh) {
      o.material.wireframe = wire && !cfg.fixed;
      materialView(o);
    }
  });
};
$("#light").onclick = () => {
  key.position.x *= -1;
  rim.position.x *= -1;
  $("#light").classList.toggle("active");
};
function save(data, ext) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([data]));
  a.download = ($("#name").value || "Character") + ext;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
$("#obj").onclick = async () => {
  try {
    save(await (await post("cage", JSON.stringify(cfg))).arrayBuffer(), ".obj");
  } catch (e) {
    status(e.message);
  }
};
function pick(accept, fn) {
  const b = $("#file");
  b.value = "";
  b.accept = accept;
  b.onchange = async () => {
    try {
      if (b.files.length) await fn(b.files[0]);
    } catch (e) {
      status(e.message);
    }
  };
  b.click();
}
$("#save").onclick = () =>
  save(
    JSON.stringify({ name: $("#name").value, cfg, weights }, null, 2),
    ".json",
  );
$("#load").onclick = () =>
  pick(".json", async (f) => {
    const data = JSON.parse(await f.text());
    const next = { ...defaults };
    for (let [k, v] of Object.entries(defaults)) {
      const x = data.cfg[k] ?? v;
      if (k === "fixed") {
        next.fixed = !!data.cfg.fixed;
        continue;
      }
      if (
        typeof v === "number"
          ? !Number.isFinite(x) || x < 0 || x > 100
          : k === "cut"
            ? !["Bare", "Bob", "Long", "Sweep"].includes(x)
            : !/^([0-9a-f]{6})$/i.test(x)
      )
        throw Error("Invalid project");
      next[k] = x;
    }
    if (![0, 1, 2].includes(next.lod)) throw Error("Invalid LOD");
    if (data.cfg.clip) {
      await post("validate", data.cfg.clip);
      next.clip = data.cfg.clip;
    }
    checkpoint();
    stop();
    weights = data.weights || {};
    $("#name").value = data.name;
    highlight("");
    update(next);
  });
$("#photo").onclick = () => renderer.domElement.toBlob((b) => save(b, ".png"));
$("#export").onclick = () => save(bytes, "_LOD" + cfg.lod + ".glb");
panel();
buttons();
highlight("Neutral");
focus();
refresh();
renderer.setAnimationLoop((time) => {
  if (reel) {
    let i = Math.floor(time / 1600) % 6;
    if (i !== last) {
      last = i;
      pose(Object.keys(poses)[i], true);
    }
  }
  if (model) {
    const wave = testing ? Math.sin(time * 0.0025) : 0;
    model.getObjectByName("Head").rotation.y = wave * 0.42;
    model.getObjectByName("ForearmL").rotation.x = -Math.abs(wave) * 0.88;
    model.getObjectByName("UpperArmL").rotation.z = Math.abs(wave) * 0.6;
  }
  if (loaded && action) mixer.setTime(time * 0.001);
  else if (face)
    for (let [name, i] of Object.entries(face.morphTargetDictionary))
      face.morphTargetInfluences[i] +=
        0.21 *
        ((weights[name] || 0) *
          (cfg.fixed && name === "jawOpen"
            ? 1 - (weights.mouthClose || 0)
            : 1) -
          face.morphTargetInfluences[i]);
  controls.update();
  renderer.render(scene, cam);
});

// Reference images remain browser-local and independent of portrait fitting.
const board = $("#board"),
  ref = $("#board img");
let scale = 1,
  panX = 0,
  panY = 0;
function place() {
  ref.style.transform =
    "translate(" + panX + "px," + panY + "px) scale(" + scale + ")";
}
function resetRef() {
  scale = 1;
  panX = panY = 0;
  place();
}
function closeRef() {
  URL.revokeObjectURL(ref.src);
  ref.removeAttribute("src");
  board.hidden = true;
  $("#compare").classList.remove("active");
}
function chooseRef() {
  pick("image/*", async (file) => {
    const uri = URL.createObjectURL(file);
    const im = new Image();
    im.src = uri;
    try {
      await im.decode();
    } catch {
      URL.revokeObjectURL(uri);
      throw Error("Choose a readable image");
    }
    closeRef();
    resetRef();
    ref.src = uri;
    board.hidden = false;
    $("#compare").classList.add("active");
  });
}
$("#compare").onclick = () => (board.hidden ? chooseRef() : closeRef());
$("#changeRef").onclick = chooseRef;
$("#refReset").onclick = resetRef;
$("#unpin").onclick = closeRef;
ref.onpointerdown = (e) => ref.setPointerCapture(e.pointerId);
ref.onpointermove = (e) => {
  if (ref.hasPointerCapture(e.pointerId)) {
    panX += e.movementX;
    panY += e.movementY;
    place();
  }
};
ref.onwheel = (e) => {
  e.preventDefault();
  scale = Math.max(0.4, Math.min(8, scale * Math.exp(-e.deltaY * 0.001)));
  place();
};
ref.ondblclick = resetRef;
