const { chromium } = require("playwright");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const validator = require("gltf-validator");
(async () => {
  fs.mkdirSync("local", { recursive: true });
  const browser = await chromium.launch({
    channel: "msedge",
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 840 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (e) => {
      if (e.type() === "error") errors.push(e.text().slice(0, 300));
    });
    page.setDefaultTimeout(12000);
    await page.goto("http://127.0.0.1:8765");
    async function ready() {
      await page.waitForFunction(
        () =>
          document.querySelector("#tris").textContent.length &&
          !document.querySelector("#export").disabled,
      );
    }
    async function snap(name) {
      await ready();
      await page.waitForTimeout(650);
      await page.screenshot({ path: "local/" + name + ".png" });
    }
    async function choose(sel, file) {
      const fc = page.waitForEvent("filechooser");
      await page.click(sel);
      await (await fc).setFiles(file);
    }
    async function download(sel, path) {
      const dl = page.waitForEvent("download");
      await page.click(sel);
      await (await dl).saveAs("local/" + path);
    }
    await snap("ui");
    await page.click("#center");
    await snap("painted");
    await page.click("#wire");
    await snap("quads");
    await page.click("#wire");
    await page.click("#checker");
    await page.click("#full");
    await snap("checker");
    await page.click("#portrait");
    await page.click("#checker");
    await download("#obj", "bind.obj");
    const polygons = fs
      .readFileSync("local/bind.obj", "utf8")
      .split("\n")
      .filter((line) => line.startsWith("f "));
    assert.equal(polygons.length, 61938);
    assert(polygons.every((line) => line.split(" ").length === 5));
    await page.click("#clay");
    await snap("clay");
    await page.mouse.move(845, 464);
    await page.mouse.down();
    await page.mouse.move(747, 464, { steps: 6 });
    await page.mouse.up();
    await snap("clay-side");
    await page.click("#clay");
    await snap("painted-side");
    await page.click("#center");
    if (fs.existsSync("refs")) {
      const imgs = fs
        .readdirSync("refs")
        .filter((x) => x.endsWith(".jpg"))
        .sort();
      if (imgs.length > 17) {
        await choose("#compare", "refs/" + imgs[17]);
        await page.waitForSelector("#board img");
        await snap("compare");
        await page.click("#unpin");
      }
    }
    await page.click("#full");
    await snap("full");
    await page.click("#portrait");
    await page.click("text=Shock");
    await snap("shock");
    await page.click("text=Neutral");
    await page.click("text=Motion");
    await page.click("#rig");
    await snap("cage-rig");
    await page.click("#rig");
    await page.click('nav button:has-text("Face")');
    await download("#export", "cage-download.glb");
    await page.selectOption("#base", "legacy");
    await ready();
    for (let lod = 1; lod <= 2; lod++) {
      await page.selectOption("#lod", String(lod));
      await snap("lod" + lod);
      assert.equal(await page.inputValue("#lod"), String(lod));
    }
    await page.click("text=Motion");
    assert.equal(await page.locator("[data-key]").count(), 52);
    for (const key of await page.locator("#library option").allTextContents()) {
      if (key.includes("…")) continue;
      await page.selectOption("#library", key);
      assert(
        await page
          .locator("[data-key]")
          .evaluateAll((els) => els.some((el) => +el.value > 0)),
        key,
      );
    }
    await page.click("#fit");
    await choose("#capture", "sample.csv");
    await page.waitForSelector("#clearClip");
    await snap("motion");
    await download("#export", "download.glb");
    await page.click("#rig");
    await snap("rig");
    await page.click("#rig");
    await page.click("#clearClip");
    await ready();
    await page.click('nav button:has-text("Face")');
    await page.selectOption("#lod", "0");
    await ready();
    await download("#save", "project.json");
    if (fs.existsSync("character test")) {
      let i = 0;
      for (let f of fs
        .readdirSync("character test")
        .filter((x) => x.endsWith(".jpg"))) {
        await choose("#fit", "character test/" + f);
        await page.waitForFunction(
          () => document.querySelector("[data-key=Stylize]").value === "0",
        );
        await snap("fit" + i);
        await page.fill("[data-key=Stylize]", "76");
        await snap("style" + i++);
      }
    }
    await page.click("#random");
    await ready();
    await page.click("#undo");
    await ready();
    await choose("#load", "local/project.json");
    await snap("restored");
    assert.equal(await page.inputValue("[data-key=Width]"), "50");
    assert.deepEqual(errors, []);
    for (const file of [
      "cage-download.glb",
      "download.glb",
      "Vera_LOD0.glb",
      "Vera_LOD1.glb",
      "Vera_LOD2.glb",
    ]) {
      const r = await validator.validateBytes(fs.readFileSync("local/" + file));
      console.log(
        file,
        r.issues.numErrors,
        "errors",
        r.issues.numWarnings,
        "warnings",
        r.issues.messages.slice(0, 1),
      );
      assert.equal(r.issues.numErrors, 0);
    }
  } finally {
    await browser.close();
  }
})();
