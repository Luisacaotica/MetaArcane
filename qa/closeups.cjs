// Offline GLB rendering in a clean process. Request routing never opens a port.
const fs = require("node:fs"),
  path = require("node:path"),
  { chromium } = require("playwright");
(async () => {
  const [file, folder = "local/qa"] = process.argv.slice(2);
  if (!file)
    throw Error("Usage: node qa/closeups.cjs local/Fixed.glb local/qa");
  fs.mkdirSync(folder, { recursive: true });
  const root = path.resolve("node_modules/three");
  const browser = await chromium.launch({
    channel: "msedge",
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 512, height: 512 },
    });
    page.on("pageerror", (e) => console.error(e));
    await page.route("**/*", async (route) => {
      const request = new URL(route.request().url());
      if (request.origin !== "http://audit.test") return route.abort();
      if (request.pathname === "/")
        return route.fulfill({
          contentType: "text/html",
          body: '<body style="margin:0"><script type=importmap>{"imports":{"three":"/build/three.module.js"}}</script></body>',
        });
      if (request.pathname === "/character.glb")
        return route.fulfill({ path: file, contentType: "model/gltf-binary" });
      const item = path.resolve(root, "." + request.pathname);
      if (!item.startsWith(root + path.sep) || !item.endsWith(".js"))
        return route.abort();
      return route.fulfill({
        path: item,
        contentType: "application/javascript",
      });
    });
    await page.goto("http://audit.test/");
    await page.evaluate(async () => {
      const THREE = await import("three");
      const { GLTFLoader } =
        await import("/examples/jsm/loaders/GLTFLoader.js");
      const renderer = new THREE.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
      });
      renderer.setSize(512, 512);
      document.body.appendChild(renderer.domElement);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x374254);
      const glb = await new GLTFLoader().loadAsync("/character.glb");
      const model = glb.scene;
      const face = model.getObjectByName("Face");
      scene.add(model, new THREE.HemisphereLight(0xfff6ee, 0xecc8de, 1.89));
      const key = new THREE.DirectionalLight(0xffe9e9, 1.93);
      key.position.set(-4, 6, 5);
      scene.add(key);
      const image = face.material.map.image;
      const canvas = document.createElement("canvas");
      canvas.width = image.width;
      canvas.height = image.height;
      const ctx = canvas.getContext("2d");
      const cell = Math.max(
        4,
        Math.round(Math.min(canvas.width, canvas.height) / 72),
      );
      for (let x = 0; x < canvas.width; x += cell)
        for (let y = 0; y < canvas.height; y += cell) {
          ctx.fillStyle = (x / cell + y / cell) % 2 ? "#d6dde4" : "#536170";
          ctx.fillRect(x, y, cell, cell);
        }
      const texture = new THREE.CanvasTexture(canvas);
      texture.flipY = false;
      texture.colorSpace = THREE.SRGBColorSpace;
      const check = new THREE.MeshBasicMaterial({
        map: texture,
        side: THREE.DoubleSide,
      });
      const clay = new THREE.MeshStandardMaterial({
        color: 0xbfbfbb,
        roughness: 0.94,
      });
      const brows = model.getObjectByName("Brows");
      const browMaterial = brows?.material;
      const original = face.material;
      const bones = face.skeleton.bones;
      const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 4);
      window.renderView = ([
        mode,
        bone,
        offset,
        width,
        yaw,
        pose,
        expression,
        strength = 1,
      ]) => {
        bones.forEach((b) => b.rotation.set(0, 0, 0));
        face.morphTargetInfluences.fill(0);
        if (pose)
          model.getObjectByName(pose[0]).rotation[pose[1]] =
            (pose[2] * Math.PI) / 180;
        if (expression)
          face.morphTargetInfluences[face.morphTargetDictionary[expression]] =
            strength;
        model.traverse((o) => {
          if (o.isMesh) o.visible = o === face || mode === "paint";
        });
        if (brows) {
          brows.visible = mode !== "check";
          brows.material = mode === "clay" ? clay : browMaterial;
          brows.morphTargetInfluences = face.morphTargetInfluences;
        }
        face.material =
          mode === "check" ? check : mode === "clay" ? clay : original;
        const at = model
          .getObjectByName(bone)
          .getWorldPosition(new THREE.Vector3())
          .add(new THREE.Vector3(...offset));
        camera.left = camera.bottom = -width / 2;
        camera.right = camera.top = width / 2;
        camera.updateProjectionMatrix();
        camera.position.set(Math.sin(yaw), 0, Math.cos(yaw)).add(at);
        camera.lookAt(at);
        renderer.render(scene, camera);
        return renderer.domElement.toDataURL();
      };
    });
    const views = {
      portrait: ["paint", "Head", [0, 0.059, 0], 0.315, 0.12],
      lips: ["paint", "Head", [0, 0.018, 0], 0.11, 0.19, null, "jawOpen"],
      eyelid: [
        "paint",
        "Head",
        [0.031, 0.098, 0],
        0.094,
        0.05,
        null,
        "eyeBlinkLeft",
      ],
      cheek: ["clay", "Head", [0, 0.069, 0], 0.246, 0.68],
      neck: ["check", "Neck", [0, 0.041, 0.02], 0.215, 0.42],
      arm: ["check", "ForearmL", [0, 0, 0], 0.36, 0.2],
      leg: ["check", "ShinL", [0, 0, 0], 0.54, 0.2],
      hand: ["check", "HandL", [0.015, -0.041, 0], 0.25, 0.15],
      turn: ["clay", "Neck", [0, 0.044, 0], 0.28, 0.4, ["Head", "y", 55]],
      lift: [
        "clay",
        "UpperArmL",
        [0, 0, 0],
        0.32,
        0.31,
        ["UpperArmL", "z", 95],
      ],
      knee: ["clay", "ShinL", [0, 0, 0], 0.35, -1.26, ["ShinL", "x", 94]],
      hip: ["clay", "ThighL", [0, 0, 0], 0.37, 1.2, ["ThighL", "x", -73]],
    };
    if (process.argv.includes("--eyes")) {
      const rows = await page.evaluate(() => {
        const sheet = document.createElement("canvas");
        sheet.width = 1200;
        sheet.height = 4 * 160;
        const ctx = sheet.getContext("2d");
        return (async () => {
          for (const [row, [mode, yaw]] of [
            ["paint", 0],
            ["clay", 0],
            ["paint", 0.65],
            ["clay", 0.65],
          ].entries()) {
            for (const [col, w] of [0, 0.25, 0.5, 0.75, 1].entries()) {
              const im = new Image();
              im.src = window.renderView([
                mode,
                "Head",
                [0.033, 0.098, 0.084],
                0.065,
                yaw,
                null,
                "eyeBlinkLeft",
                w,
              ]);
              await im.decode();
              ctx.drawImage(
                im,
                0,
                85,
                512,
                342,
                col * 240,
                row * 160,
                240,
                160,
              );
            }
          }
          return sheet.toDataURL();
        })();
      });
      fs.writeFileSync(
        path.join(folder, "eyes.png"),
        Buffer.from(rows.split(",")[1], "base64"),
      );
      return;
    }
    for (const [name, spec] of Object.entries(views)) {
      const uri = await page.evaluate((v) => window.renderView(v), spec);
      fs.writeFileSync(
        path.join(folder, name + ".png"),
        Buffer.from(uri.split(",")[1], "base64"),
      );
    }
    console.log(Object.keys(views).length, "close-ups rendered");
  } finally {
    await browser.close();
  }
})();
