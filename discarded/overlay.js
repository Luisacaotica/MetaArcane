import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const $ = (s) => document.querySelector(s),
  N = 840;
function canvas() {
  const c = document.createElement("canvas");
  c.width = c.height = N;
  return c;
}
const views = ["Front · 0°", "Profile · 90°", "Three-quarter · 42°"].map(
  (name, i) => {
    const figure = document.createElement("figure"),
      label = document.createElement("figcaption"),
      c = canvas();
    label.textContent = name;
    figure.append(c, label);
    $("main").append(figure);
    return { angle: ([0, 90, 42][i] * Math.PI) / 180, ctx: c.getContext("2d") };
  },
);
async function post(url, data = {}) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "X-Studio": "1" },
    body: JSON.stringify(data),
  });
  if (!r.ok)
    throw Error(
      "Cannot load " + url + " · Check the local reference and fit files.",
    );
  return r;
}
// Keep the depth tests separate. Blending intersecting meshes in one depth
// buffer would hide the parts where the character falls behind the reference.
function outline(ctx, rgb) {
  const pixels = ctx.getImageData(0, 0, N, N).data,
    c = canvas(),
    g = c.getContext("2d"),
    mask = g.createImageData(N, N);
  for (let i = 3; i < pixels.length; i += 4) {
    if (
      pixels[i] >= 128 &&
      (pixels[i - 12] < 128 ||
        pixels[i + 12] < 128 ||
        pixels[i - N * 12] < 128 ||
        pixels[i + N * 12] < 128)
    )
      mask.data.set(rgb, i - 3);
  }
  g.putImageData(mask, 0, 0);
  return c;
}
async function render(renderer, id) {
  const ref = id === "reference";
  const r = await post(ref ? "/reference" : "/model", {
    fixed: true,
    cut: "Bare",
    "Surface fit": id === "fit" ? 100 : 0,
  });
  const { scene: model } = await new GLTFLoader().parseAsync(
    await r.arrayBuffer(),
    "/",
  );
  const scene = new T.Scene(),
    key = new T.DirectionalLight(0xfff7ee, 2.2);
  key.position.set(-3, 5, 4);
  scene.add(model, new T.HemisphereLight(0xffffff, 0xbab3af, 1.25), key);
  const clay = new T.MeshStandardMaterial({
    color: ref ? 0xe5b18b : 0x87c4db,
    roughness: 1,
  });
  const meshes = [];
  model.traverse((o) => {
    if (!o.isMesh) return;
    o.visible = ref || ["Face", "Brows"].includes(o.name);
    if (o.visible) meshes.push([o, o.material]);
  });
  if (!meshes.length) throw Error("Missing neutral mesh");
  const h = ref ? 0.59 : 0.132,
    center = new T.Vector3(0, ref ? 0.0133 : 1.559, 0);
  for (const view of views) {
    const camera = new T.OrthographicCamera(-h, h, h, -h, 0.01, 10);
    camera.position
      .copy(center)
      .add(
        new T.Vector3(3 * Math.sin(view.angle), 0, 3 * Math.cos(view.angle)),
      );
    camera.lookAt(center);
    const layer = (view[id] = {});
    for (const mode of ["clay", "paint"]) {
      for (const [o, material] of meshes)
        o.material = mode === "paint" ? material : clay;
      renderer.render(scene, camera);
      const c = (layer[mode] = canvas()),
        ctx = c.getContext("2d");
      ctx.drawImage(renderer.domElement, 0, 0);
      if (mode === "clay")
        layer.edge = outline(
          ctx,
          ref ? [255, 174, 100, 255] : [93, 232, 250, 255],
        );
    }
  }
  clay.dispose();
  model.traverse((o) => {
    if (o.isMesh) {
      o.geometry.dispose();
      o.material.map?.dispose();
      o.material.dispose();
    }
  });
}
let id = "original";
function draw() {
  const a = Number($("#alpha").value) / 100,
    mode = $("#paint").checked ? "paint" : "clay";
  $("output").value = Math.round(a * 100) + "%";
  for (const name of ["original", "fit"])
    $("#" + name).setAttribute("aria-pressed", name === id);
  $("strong").textContent = "● " + $("#" + id).textContent;
  for (const v of views) {
    if (!v[id]) continue;
    const g = v.ctx;
    g.clearRect(0, 0, N, N);
    if (a < 1) g.drawImage(v.reference[mode], 0, 0);
    g.globalAlpha = a;
    g.drawImage(v[id][mode], 0, 0);
    g.globalAlpha = 1;
    if ($("#edges").checked) {
      if (a < 1) g.drawImage(v.reference.edge, 0, 0);
      if (a > 0) g.drawImage(v[id].edge, 0, 0);
    }
  }
}
async function init() {
  const flags = await (await post("/features")).json();
  const renderer = new T.WebGLRenderer({
    alpha: true,
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(N, N);
  try {
    await render(renderer, "reference");
    await render(renderer, "original");
    draw();
    document.querySelectorAll("input").forEach((o) => (o.oninput = draw));
    if (flags.fit) {
      $("#status").textContent = "Rendering fitted head…";
      await render(renderer, "fit");
      $("#fit").disabled = false;
      $("nav a").hidden = false;
      for (const name of ["original", "fit"])
        $("#" + name).onclick = () => {
          id = name;
          draw();
        };
    }
    $("#status").textContent = flags.fit
      ? ""
      : "Run python -m author.align to enable surface fit.";
    document.body.dataset.ready = "true";
  } finally {
    renderer.dispose();
  }
}
init().catch((e) => {
  $("#status").textContent = e.message;
  console.error(e);
});
