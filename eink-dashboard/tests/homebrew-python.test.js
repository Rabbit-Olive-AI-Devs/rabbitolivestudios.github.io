const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.join(__dirname, "..");
const paths = () => import(path.join(root, "scripts", "eink-paths.mjs"));
const HOMEBREW = "/opt/homebrew/bin/python3";
const SHIM = "/usr/bin/python3";

test("pythonBin: launchd always gets Homebrew Python, even when the file is absent", async () => {
  const { pythonBin, HOMEBREW_PYTHON } = await paths();
  assert.equal(HOMEBREW_PYTHON, HOMEBREW);
  const exists = () => false;
  const launchd = { PATH: "/usr/bin:/bin:/usr/sbin:/sbin" };
  assert.equal(pythonBin({ env: launchd, exists, platform: "darwin" }), HOMEBREW);
  assert.equal(pythonBin({ env: { PATH: "" }, exists, platform: "linux" }), HOMEBREW);
  assert.equal(pythonBin({
    env: { PATH: "/usr/local/bin:/usr/bin", XPC_SERVICE_NAME: "com.eink.storybook-epub" },
    exists: (p) => p === "/usr/local/bin/python3",
    platform: "darwin",
  }), HOMEBREW);
});

test("pythonBin: a dev shell prefers Homebrew, else a PATH python3 that is not Apple's shim", async () => {
  const { pythonBin } = await paths();
  assert.equal(pythonBin({
    env: { PATH: "/usr/bin:/bin" },
    exists: (p) => p === HOMEBREW || p === SHIM,
    platform: "darwin",
  }), HOMEBREW);
  assert.equal(pythonBin({
    env: { PATH: "/usr/bin:/usr/local/bin" },
    exists: (p) => p === SHIM || p === "/usr/local/bin/python3",
    platform: "darwin",
  }), "/usr/local/bin/python3");
  assert.equal(pythonBin({
    env: { PATH: "/usr/bin:/bin" },
    exists: (p) => p === SHIM,
    platform: "darwin",
  }), HOMEBREW);
  assert.equal(pythonBin({
    env: { PATH: "/usr/bin:/bin" },
    exists: (p) => p === SHIM,
    platform: "linux",
  }), SHIM);
});

test("launchd templates and the installer pin Homebrew Python", () => {
  const dir = path.join(root, "scripts", "launchd");
  const plists = fs.readdirSync(dir).filter((name) => name.endsWith(".plist")).sort();
  assert.deepEqual(plists, [
    "com.eink.art-brief.plist",
    "com.eink.serial-run.plist",
    "com.eink.serial-weekly.plist",
    "com.eink.series-heartbeat.plist",
    "com.eink.series-mailbox.plist",
    "com.eink.series-weekly.plist",
    "com.eink.storybook-epub.plist",
    "com.eink.storybook.plist",
  ]);
  for (const name of plists) {
    const xml = fs.readFileSync(path.join(dir, name), "utf8");
    const args = xml.split("<key>ProgramArguments</key>")[1].split("</array>")[0];
    const first = args.match(/<string>([^<]+)<\/string>/)[1];
    assert.equal(first, HOMEBREW, name);
    assert.equal(xml.includes(SHIM), false, name);
  }
  const install = fs.readFileSync(path.join(dir, "install.sh"), "utf8");
  assert.match(install, /PYTHON="\/opt\/homebrew\/bin\/python3"/);
  assert.match(install, /s#<string>\/usr\/bin\/python3<\/string>#<string>\$PYTHON<\/string>#/);
  assert.doesNotMatch(install, /command -v python3/);

  const rewrite = (xml) => execFileSync("bash", ["-c", [
    'PYTHON="/opt/homebrew/bin/python3"',
    'NODE="/custom/bin/node"',
    'sed -e "s#/opt/homebrew/bin/node#$NODE#g" -e "s#<string>/usr/bin/python3</string>#<string>$PYTHON</string>#"',
  ].join("; ")], { input: xml, encoding: "utf8" });
  const shim = "<string>/usr/bin/python3</string>\n<string>/opt/homebrew/bin/node</string>\n";
  const rewritten = rewrite(shim);
  assert.equal(rewritten, "<string>/opt/homebrew/bin/python3</string>\n<string>/custom/bin/node</string>\n");
  const already = "<string>/opt/homebrew/bin/python3</string>\n<string>/opt/homebrew/bin/node</string>\n";
  assert.equal(rewrite(already), "<string>/opt/homebrew/bin/python3</string>\n<string>/custom/bin/node</string>\n");
});

test("job-facing Python entry points do not call Apple's shim or a bare python3", () => {
  const storybook = fs.readFileSync(path.join(root, "scripts", "storybook.mjs"), "utf8");
  assert.match(storybook, /execFileSync\(pythonBin\(\), \["-I"/);
  assert.equal(storybook.includes(SHIM), false);
  const family = fs.readFileSync(path.join(root, "scripts", "family-selection.mjs"), "utf8");
  assert.match(family, /spawnSync\(pythonBin\(\), \['-I'/);
  assert.equal(family.includes("'python3'"), false);
  assert.equal(family.includes(SHIM), false);
  const mailbox = fs.readFileSync(path.join(root, "scripts", "series-mailbox.mjs"), "utf8");
  assert.match(mailbox, /Bash\(\$\{HOMEBREW_PYTHON\} -E -P \$\{REPO\}\/scripts\/series-paint\/:\*\)/);
  assert.equal(mailbox.includes("Bash(python3"), false);
  const chapter = fs.readFileSync(path.join(root, "scripts", "series-agent", "chapter.md"), "utf8");
  assert.equal(chapter.includes("`python3 "), false);
  assert.equal((chapter.match(/\/opt\/homebrew\/bin\/python3 -E -P/g) || []).length, 2);
  for (const rel of ["scripts/storybook-epub.py", "scripts/materialize-exec.py", "scripts/family-pick.py"]) {
    assert.equal(fs.readFileSync(path.join(root, rel), "utf8").split("\n")[0], "#!/opt/homebrew/bin/python3", rel);
    assert.equal(fs.readFileSync(path.join(root, rel), "utf8").includes("#!/usr/bin/env python3"), false, rel);
  }
});
