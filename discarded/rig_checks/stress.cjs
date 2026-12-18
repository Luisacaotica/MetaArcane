const { chromium } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");
const input = path.resolve(process.argv[2] || "local/Fixed.glb");
const holdout=process.argv.includes("--holdout");
const dir = path.resolve(holdout ? "local/holdout":"local/rig_checks");
fs.mkdirSync(dir, { recursive: true });
const three = path.resolve("node_modules/three");
// Positive X is anatomical left. XYZ Euler angles in degrees, relative to bind.
// Pose studies are silhouettes and motion constraints, not tracked joint data.
const studies = holdout ? require("./holdout.json") : require("./studies.json");
(async () => {
  const browser = await chromium.launch({
    channel: "msedge",
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1500, height: 810 },
    });
    page.on("pageerror", (e) => console.error(e));
    await page.route("**/*", async (route) => {
      const url = new URL(route.request().url());
      if (url.origin !== "http://rig.local") return route.abort();
      if (url.pathname === "/")
        return route.fulfill({
          contentType: "text/html",
          body: `<!doctype html><style>body{margin:0}</style><script type="importmap">{"imports":{"three":"/build/three.module.js"}}</script><canvas width="1500" height="810"></canvas>`,
        });
      if (url.pathname === "/source.glb") return route.fulfill({ path: input });
      const file = path.resolve(three, "." + url.pathname);
      if (!file.startsWith(three + path.sep) || !file.endsWith(".js"))
        return route.abort();
      return route.fulfill({ path: file, contentType: "text/javascript" });
    });
    await page.goto("http://rig.local/");
    const results = await page.evaluate(async (studies) => {
      const T = await import("three");
      const { GLTFLoader } =
        await import("/examples/jsm/loaders/GLTFLoader.js");
      const { scene } = await new GLTFLoader().loadAsync("/source.glb");
      const skin = scene.getObjectByName("Face");
      const geom = skin.geometry;
      const p = geom.attributes.position;
      const j = geom.attributes.skinIndex,
        w = geom.attributes.skinWeight;
      const bones = skin.skeleton.bones;
      if (!skin.material.map || !bones.find((b) => b.name === "FootL"))
        throw Error("Expected clothed fixed MetaArcane GLB");
      const light = new T.DirectionalLight(0xffefe5, 2.1);
      light.position.set(-4, 6, 5);
      scene.add(new T.HemisphereLight(0xffffff, 0xb7abc3, 1.6), light);
      const renderer = new T.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
      });
      renderer.setSize(300, 328);
      renderer.setClearColor(0x303846);
      const canvas = document.querySelector("canvas"),
        ctx = canvas.getContext("2d");
      const xyz = new T.Vector3(),
        b0 = new T.Vector3(),
        b1 = new T.Vector3();
      const rows = [];
      studies.forEach(([title, focus, size, yaw, pose], i) => {
        for (const key of Object.keys(pose)) {
          if (!bones.some((b) => b.name === key))
            throw Error("Missing bone " + key);
        }
        const moved = bones.map((b) => {
          for (; b; b = b.parent) if (pose[b.name]) return true;
          return false;
        });
        const part = new Uint8Array(p.count);
        for (let v = 0; v < p.count; v++)
          for (let k = 0; k < 4; k++)
            if (moved[j.array[4 * v + k]] && w.array[4 * v + k] > 0)
              part[v] = 1;
        const idx = geom.index.array;
        const pairs = new Set(),
          edges = [];
        for (let q = 0; q < idx.length; q += 3)
          for (let a = 0; a < 3; a++) {
            const u = idx[q + a],
              v = idx[q + ((a + 1) % 3)];
            if (!part[u] && !part[v]) continue;
            const key = Math.min(u, v) * p.count + Math.max(u, v);
            if (pairs.has(key)) continue;
            pairs.add(key);
            const dist = b0
              .fromBufferAttribute(p, u)
              .distanceTo(b1.fromBufferAttribute(p, v));
            if (dist >= 0.001) edges.push([u, v, dist]);
          }
        const samples = [];
        const pts = new Map();
        for (const [u, v] of edges) {
          if (!pts.has(u)) pts.set(u, xyz.clone());
          if (!pts.has(v)) pts.set(v, xyz.clone());
        }
        for (const t of [0, 0.25, 0.5, 0.75, 1]) {
          for (const b of bones)
            b.rotation.set(
              ...(pose[b.name] || [0, 0, 0]).map(
                (x) => (x * t * Math.PI) / 180,
              ),
            );
          scene.updateMatrixWorld(true);
          for (const [id, v] of pts)
            skin.applyBoneTransform(id, v.fromBufferAttribute(p, id));
          let short = 0,
            long = 0,
            max = 0,
            min = Infinity,
            compressed = [],
            worst = [];
          for (const [u, v, len] of edges) {
            const ratio = pts.get(u).distanceTo(pts.get(v)) / len;
            if (!Number.isFinite(ratio)) throw Error("Invalid deformation");
            if (ratio > max) {
              max = ratio;
              worst = [u, v];
            }
            if (ratio < min) {
              min = ratio;
              compressed = [u, v];
            }
            if (ratio < 0.5) short++;
            if (ratio > 2) long++;
          }
          if (!edges.length || (!t && (max > 1.001 || min < 0.999)))
            throw Error("Invalid rest pose or missing edges");
          samples.push({
            t,
            min: +min.toFixed(3),
            max: +max.toFixed(3),
            short,
            long,
            worst,
            compressed,
          });
        }
        rows.push({ title, focus, pose, edges: edges.length, samples });
        const target = scene.getObjectByName(focus).getWorldPosition(xyz);
        if (title === "Low squat") target.y += 0.22;
        const cw = (size * 300) / 328;
        const camera = new T.OrthographicCamera(
          -cw / 2,
          cw / 2,
          size / 2,
          -size / 2,
          0.01,
          10,
        );
        camera.position
          .set(
            3 * Math.sin((yaw * Math.PI) / 180),
            0.15,
            3 * Math.cos((yaw * Math.PI) / 180),
          )
          .add(target);
        camera.lookAt(target);
        renderer.render(scene, camera);
        const x = (i % 5) * 300,
          y = Math.floor(i / 5) * 405;
        ctx.fillStyle = "#171b24";
        ctx.fillRect(x, y, 300, 405);
        ctx.drawImage(renderer.domElement, x, y);
        const { max, min, short, long } = samples.at(-1);
        ctx.font = "bold 18px Segoe UI";
        ctx.fillStyle = "#f0f3ff";
        ctx.fillText(title, x + 14, y + 356);
        ctx.font = "15px Consolas";
        ctx.fillStyle = short + long ? "#ffb085" : "#91daca";
        ctx.fillText(
          "×" +
            min.toFixed(2) +
            " – " +
            max.toFixed(2) +
            "    " +
            (short + long) +
            " flagged",
          x + 14,
          y + 383,
        );
      });
      return rows;
    }, studies);
    await page.screenshot({ path: path.join(dir, "poses.png") });
    fs.writeFileSync(
      path.join(dir, "poses.json"),
      JSON.stringify(results, null, 2),
    );
    console.table(
      results.map(({ title, edges, samples }) => ({
        title,
        edges,
        ...samples.at(-1),
      })),
    );
    if (results.some((r) => r.samples.some((s) => s.short + s.long)))
      process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();

