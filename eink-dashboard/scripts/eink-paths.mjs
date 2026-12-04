/**
 * Where this Mac keeps Dropbox and the Photos library, so the same jobs run on the Mac mini or the
 * MacBook (DECISIONS #99). ~/.config/eink/paths.json, every key optional:
 *
 *   {"dropbox": "/Users/quark/Dropbox",
 *    "photosLibrary": "/Users/quark/Pictures/Photos Library.photoslibrary",
 *    "familyTmp": "/Users/quark/Pictures/.eink-family-tmp"}
 *
 * Without the file: the Mac mini's external SSD. scripts/storybook-epub.py reads the same file.
 *
 * Python for Node spawns is Homebrew's interpreter (DECISIONS #110). launchd's default PATH is
 * /usr/bin:/bin:/usr/sbin:/sbin, so a bare `python3` is Apple's /usr/bin/python3 shim (exit 69).
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const SSD = "/Volumes/SamsungSSD";

/** Apple Silicon Homebrew. LaunchAgents and their Node children use this, not /usr/bin/python3. */
export const HOMEBREW_PYTHON = "/opt/homebrew/bin/python3";

const APPLE_PYTHON_SHIM = "/usr/bin/python3";
const LAUNCHD_PATH = "/usr/bin:/bin:/usr/sbin:/sbin";

function launchedByLaunchd(env) {
  if (env.XPC_SERVICE_NAME) return true;
  const pathEnv = env.PATH ?? "";
  return pathEnv === "" || pathEnv === LAUNCHD_PATH;
}

/**
 * Interpreter for a Node spawn. Under launchd this is always Homebrew's absolute path, even when
 * that file is missing (the spawn then fails visibly instead of calling Apple's shim). In a dev
 * shell it prefers Homebrew when installed, otherwise the first `python3` on PATH. On macOS that
 * search skips /usr/bin/python3.
 */
export function pythonBin({ env = process.env, exists = fs.existsSync, platform = process.platform } = {}) {
  if (launchedByLaunchd(env)) return HOMEBREW_PYTHON;
  if (exists(HOMEBREW_PYTHON)) return HOMEBREW_PYTHON;
  for (const dir of (env.PATH ?? "").split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, "python3");
    if (platform === "darwin" && candidate === APPLE_PYTHON_SHIM) continue;
    if (exists(candidate)) return candidate;
  }
  return HOMEBREW_PYTHON;
}

export function einkPaths(home = os.homedir()) {
  let file = {};
  try { file = JSON.parse(fs.readFileSync(path.join(home, ".config", "eink", "paths.json"), "utf8")); } catch { /* the mini's defaults */ }
  return {
    dropbox: file.dropbox ?? `${SSD}/.CloudStorage/Data/Dropbox`,
    photosLibrary: file.photosLibrary ?? `${SSD}/Pictures/Photos Library.photoslibrary`,
    familyTmp: file.familyTmp ?? `${SSD}/Pictures/.eink-family-tmp`,
  };
}
