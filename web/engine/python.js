// chunkmirage's Python that the Pyodide workers run (src/pyworker.ts), copied from the Python
// package's src/ into python/ beside this file: the engine's modules that compute (not its
// server or its readers, which Pyodide has nothing for), and all of chunkmirage_contrib, the
// ops and computed sources, so a module added there is picked up here. The workers import
// python/ as text, so the engine reads one place both in this repo and installed from npm,
// where src/ is not there: `npm pack` and `npm publish` copy it first (prepack), and the
// engine's Vite plugin (vite.js) copies it before a build or a dev server in this repo, and
// again as a file changes. python/ is not in git: src/ is the one copy there.
//
//   node python.js    copy src/ into python/ (what prepack runs)
/// <reference types="node" />
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

/** The Python package's src/, in this repo; not there in an installed package. */
export const SOURCE = fileURLToPath(new URL("../../src", import.meta.url));
/** Where the workers read the Python from. */
export const PYTHON = fileURLToPath(new URL("./python", import.meta.url));

const MODULES = ["core", "fused", "cache", "demand", "meshes", "calls", "gpu", "webgpu"].map((m) => `chunkmirage/${m}.py`);

/** Whether `path` (relative to src/, with "/") is one the workers run.
 * @param {string} path */
export function wanted(path) {
  return MODULES.includes(path) || path === "chunkmirage/sources/base.py"
    || /^chunkmirage\/ops\/[^/]+\.py$/.test(path) || /^chunkmirage_contrib\/.+\.py$/.test(path);
}

/** Whether this is the repo, with the Python package beside the engine. */
export function inRepo() {
  return existsSync(join(SOURCE, "chunkmirage", "fused.py"));
}

/** @param {string} dir @returns {string[]} */
function walk(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? (e.name === "__pycache__" ? [] : walk(join(dir, e.name))) : [join(dir, e.name)]);
}

/** Copy one file of src/ (`path` relative to it, with "/") into python/, or remove its copy
 * once it is gone. A copy is written only when it differs, and under another name first,
 * then renamed into place, so a second dev server or build copying at the same time never
 * reads a file half written, nor finds it missing.
 * @param {string} path */
export function copyOne(path) {
  const from = join(SOURCE, path), to = join(PYTHON, path);
  if (!existsSync(from)) { rmSync(to, { force: true }); return; }
  if (existsSync(to) && readFileSync(to).equals(readFileSync(from))) return;
  mkdirSync(dirname(to), { recursive: true });
  const part = `${to}.${process.pid}.part`;
  copyFileSync(from, part);
  renameSync(part, to);
}

/** python/ as src/ has it: every file the workers run, and nothing else (a copy whose file
 * is gone from src/, or no longer run, is removed). python/ is updated in place, not made
 * afresh, so two dev servers or builds started together can both run this.
 * @returns {number} the files the workers run */
export function copyPython() {
  if (!inRepo()) throw new Error(`chunkmirage's Python is not at ${SOURCE}: copy it from the repo`);
  const paths = walk(SOURCE).map((f) => relative(SOURCE, f).split(sep).join("/")).filter(wanted);
  const run = new Set(paths);
  const copies = existsSync(PYTHON) ? walk(PYTHON).map((f) => relative(PYTHON, f).split(sep).join("/")) : [];
  for (const path of copies) if (!run.has(path) && !path.endsWith(".part")) rmSync(join(PYTHON, path), { force: true });
  for (const path of paths) copyOne(path);
  return paths.length;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  console.log(`copied ${copyPython()} Python files to ${relative(process.cwd(), PYTHON) || "."}`);
}
