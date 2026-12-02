const assert = require("node:assert/strict");
const path = require("node:path");
const test = require("node:test");

const buildDir = process.env.EINK_TEST_BUILD_DIR || "/tmp/eink-dashboard-tests";
const fromBuild = (p) => require(path.join(buildDir, p));

const build = fromBuild("src/series/build.js");
const matte = fromBuild("src/series/matte.js");
const pkgv = fromBuild("src/series/package.js");
const render = fromBuild("src/series/render.js");
const { decodePNG } = fromBuild("src/png-decode.js");

function solid(w, h, [r, g, b]) {
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    rgb[i * 3] = r;
    rgb[i * 3 + 1] = g;
    rgb[i * 3 + 2] = b;
  }
  return { w, h, rgb };
}

/** One wide scene, no balloon, so the art gate is the only thing under test. */
function wideScene() {
  const p = pkgv.samplePackage();
  const scene = structuredClone(p.chapters[0].scenes[1]);
  scene.panels[0].balloons = [];
  p.chapters[0].scenes = [scene];
  return p;
}

/**
 * Solid #0E151C pad around a smaller picture, the shape of a matted wide file
 * (2800×1248 canvas, 1877×838 picture). Synthetic; not a season asset.
 */
function flatMattedInset(w, h, iw, ih) {
  const img = solid(w, h, [0x0e, 0x15, 0x1c]);
  const x0 = Math.floor((w - iw) / 2);
  const y0 = Math.floor((h - ih) / 2);
  for (let y = 0; y < ih; y++) {
    for (let x = 0; x < iw; x++) {
      const i = ((y0 + y) * w + (x0 + x)) * 3;
      const v = 80 + Math.round(36 * Math.sin(x / 33) + 22 * Math.sin(y / 19));
      img.rgb[i] = Math.min(255, v + 48);
      img.rgb[i + 1] = Math.max(0, Math.min(255, v));
      img.rgb[i + 2] = Math.max(0, v - 28);
    }
  }
  return img;
}

/** Textured streaks around a picture, inset on every side. Not a flat colour. */
function streakyBorder(w, h, inset = 0.08) {
  const x0 = Math.round(w * inset);
  const y0 = Math.round(h * inset);
  const x1 = w - x0;
  const y1 = h - y0;
  const rgb = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const band = 14 + (Math.floor(y / 4) % 6) * 9;
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      const inside = x >= x0 && x < x1 && y >= y0 && y < y1;
      if (!inside) {
        const grain = (x * 13 + y * 5) % 47;
        const v = band + grain;
        rgb[i] = v;
        rgb[i + 1] = Math.max(0, v - 8);
        rgb[i + 2] = Math.min(255, v + 6);
      } else {
        const v = 130 + Math.round(28 * Math.sin(x / 42) + 16 * Math.sin(y / 24));
        rgb[i] = Math.min(255, v + 36);
        rgb[i + 1] = Math.max(0, Math.min(255, v));
        rgb[i + 2] = Math.max(0, v - 18);
      }
    }
  }
  return { w, h, rgb };
}

/**
 * Full-bleed night sky: gradient, grain, a star on a lattice that reaches the
 * edges, and a soft nebula. `horizon` adds a textured ground under a sharp
 * skyline, which is still the picture and not a pad.
 */
function darkSky(w, h, horizon = false) {
  const rgb = new Uint8Array(w * h * 3);
  const ground = Math.floor(h * 0.62);
  let seed = horizon ? 99 : 42;
  const rnd = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      if (horizon && y >= ground) {
        const dune = Math.round(16 * Math.sin(x / 27) + 9 * Math.sin((y + x) / 11) + (x % 9));
        const v = 36 + dune;
        rgb[i] = v + 8;
        rgb[i + 1] = v;
        rgb[i + 2] = Math.max(0, v - 6);
      } else {
        const grad = 7 + Math.round(24 * (y / h));
        const grain = Math.round((rnd() - 0.5) * 12);
        const v = Math.max(0, Math.min(80, grad + grain));
        rgb[i] = v;
        rgb[i + 1] = v;
        rgb[i + 2] = Math.min(255, v + 3);
      }
    }
  }
  for (let y = 3; y < h - 2; y += 26) {
    for (let x = 3; x < w - 2; x += 31) {
      const sx = Math.min(w - 1, x + ((x * 3 + y) % 17));
      const sy = Math.min(h - 1, y + ((y * 5 + x) % 9));
      if (horizon && sy >= ground) continue;
      const mag = 170 + ((x + y * 2) % 80);
      const i = (sy * w + sx) * 3;
      rgb[i] = mag;
      rgb[i + 1] = mag;
      rgb[i + 2] = Math.min(255, mag + 20);
    }
  }
  const cx = Math.round(w * 0.66);
  const cy = Math.round(h * (horizon ? 0.28 : 0.38));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / (w * 0.18);
      const dy = (y - cy) / (h * 0.22);
      const d = dx * dx + dy * dy;
      if (d < 1) {
        const i = (y * w + x) * 3;
        rgb[i] = Math.min(255, rgb[i] + Math.round(34 * (1 - d)));
        rgb[i + 2] = Math.min(255, rgb[i + 2] + Math.round(70 * (1 - d)));
      }
    }
  }
  return { w, h, rgb };
}

function softFullBleed(w, h) {
  const rgb = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      rgb[i] = 36 + Math.round(90 * (x / w) + 24 * Math.sin(y / 18));
      rgb[i + 1] = 28 + Math.round(60 * (y / h) + 18 * Math.sin(x / 22));
      rgb[i + 2] = 16 + ((x * 3 + y) % 55);
    }
  }
  return { w, h, rgb };
}

test("a flat-matted inset picture is refused", async () => {
  // 2800×1248 with an 1877×838 picture: the same proportions as a padded wide plate.
  const img = flatMattedInset(2800, 1248, 1877, 838);
  const gate = matte.assessRgb(img);
  assert.match(gate.summary, /flat matte/);
  assert.ok(gate.contentFraction < 0.55 && gate.contentFraction > 0.4, `content fraction ${gate.contentFraction}`);
  const { problems } = await build.buildChapter(wideScene(), 1, () => img);
  assert.ok(problems.some((p) => /picture c01-s02.png has a flat matte/.test(p)), problems.join("\n"));
});

test("a streaky rectangular border is refused", async () => {
  const img = streakyBorder(1600, 714, 0.08);
  const gate = matte.assessRgb(img);
  assert.match(gate.summary, /rectangular border/);
  const { problems } = await build.buildChapter(wideScene(), 1, () => img);
  assert.ok(problems.some((p) => /rectangular border/.test(p)), problems.join("\n"));
});

test("a full-bleed dark sky, with or without a horizon, is not a matte", async () => {
  for (const horizon of [false, true]) {
    const img = darkSky(1552, 692, horizon);
    const gate = matte.assessRgb(img);
    assert.equal(gate.summary, "", gate.summary);
    assert.equal(gate.contentFraction, 1);
    const { files, problems } = await build.buildChapter(wideScene(), 1, () => img);
    assert.deepEqual(problems, [], problems.join("\n"));
    assert.ok(files.has("series/s00/c01/s02.html"));
  }
});

test("aspect more than 8% off the panel needs an explicit focus", async () => {
  const img = softFullBleed(1920, 1280);
  assert.ok(matte.aspectDrift(1920, 1280, 776, 346) > matte.ASPECT_TOLERANCE);
  const refused = await build.buildChapter(wideScene(), 1, () => img);
  assert.ok(refused.problems.some((p) => /set focus to crop on purpose/.test(p)), refused.problems.join("\n"));

  const p = wideScene();
  p.chapters[0].scenes[0].panels[0].focus = [960, 640];
  const kept = await build.buildChapter(p, 1, () => img);
  assert.deepEqual(kept.problems, [], kept.problems.join("\n"));
  assert.ok(kept.files.has("series/s00/c01/s02.html"));
});

test("the rendered 776×346 panel is refused when a flat band survives the crop", async () => {
  const p = pkgv.samplePackage();
  const scene = p.chapters[0].scenes[1];
  scene.panels[0].balloons = [];
  const img = flatMattedInset(776, 346, 700, 280);
  const { pages, problems } = await render.renderScene(p.season, p.chapters[0], scene, [{ image: img, anchors: [], clear: [] }]);
  assert.ok(problems.some((x) => /flat letterbox\/matte/.test(x)), problems.join("\n"));
  assert.deepEqual(pages, {});
});

test("approve refuses a revision with matte or border flags", () => {
  const flagged = matte.manifestFields(
    [{ page: "s10", contentFraction: 0.45, flat: true, frame: false }, { page: "s24", contentFraction: 0.7, flat: false, frame: true }],
    { width: 800, height: 480 },
  );
  assert.equal(flagged.matteChecked, true);
  assert.equal(flagged.minContentFraction, 0.45);
  assert.deepEqual(flagged.pageDims, { width: 800, height: 480 });
  assert.deepEqual(flagged.matteFlags, ["s10"]);
  assert.deepEqual(flagged.borderFlags, ["s24"]);
  assert.match(matte.matteApprovalBlock(flagged), /refusing approval: matte\/border flags/);

  const clean = matte.manifestFields(
    [{ page: "s02", contentFraction: 1, flat: false, frame: false }],
    { width: 800, height: 480 },
  );
  assert.equal(clean.matteChecked, true);
  assert.equal(clean.minContentFraction, 1);
  assert.equal(matte.matteApprovalBlock(clean), null);
  assert.equal(matte.matteApprovalBlock({ matteFlags: [], borderFlags: [] }), null);
});

test("a lettered wide page is full-bleed inside the panel, and a pasted matte is flagged for the manifest", async () => {
  const p = pkgv.samplePackage();
  const scene = p.chapters[0].scenes[1];
  const art = softFullBleed(776, 346);
  const { pages, problems } = await render.renderScene(p.season, p.chapters[0], scene, [{ image: art, anchors: [[400, 220]], clear: [] }]);
  assert.deepEqual(problems, []);
  const decoded = await decodePNG(pages.s);
  const page = { w: decoded.width, h: decoded.height, rgb: decoded.rgb };
  const gate = matte.assessRgb(matte.cropRgb(page, matte.seriesArtRect(page)));
  assert.equal(gate.summary, "", gate.summary);
  const fields = matte.manifestFields(
    [{ page: "s02", contentFraction: gate.contentFraction, flat: gate.flatSides.length > 0, frame: gate.frame !== null }],
    { width: page.w, height: page.h },
  );
  assert.equal(fields.matteChecked, true);
  assert.equal(fields.minContentFraction, 1);
  assert.deepEqual(fields.pageDims, { width: 800, height: 480 });
  assert.equal(matte.matteApprovalBlock(fields), null);

  const pasted = solid(800, 480, [255, 255, 255]);
  const bad = flatMattedInset(776, 346, 640, 260);
  for (let y = 0; y < 346; y++) {
    pasted.rgb.set(bad.rgb.subarray(y * 776 * 3, (y + 1) * 776 * 3), ((46 + y) * 800 + 12) * 3);
  }
  const found = matte.assessRgb(matte.cropRgb(pasted, matte.seriesArtRect(pasted)));
  assert.match(found.summary, /flat matte/);
  const refused = matte.manifestFields(
    [{ page: "s10", contentFraction: found.contentFraction, flat: true, frame: found.frame !== null }],
    { width: 800, height: 480 },
  );
  assert.ok(refused.minContentFraction < 0.9);
  assert.match(matte.matteApprovalBlock(refused), /s10 matte/);
});
