// The viewer uses the engine as a package: it imports "chunkmirage-web" and the subpaths its
// package.json exports, never an engine file by its path. So the viewer can move to a repo
// of its own (chunkcast) with only its dependency on the engine changed, and the engine's files
// can change without breaking it. This fails on any relative path in the viewer (an import,
// a dynamic import, a worker's or asset's new URL(...), a page's script) that leaves viewer/.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const VIEWER = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SKIP = new Set(["node_modules", "dist", "public"]);
const PATTERNS = [
  /\bfrom\s+["']([^"']+)["']/g,          // import ... from "x", export ... from "x"
  /\bimport\s+["']([^"']+)["']/g,        // import "x"
  /\bimport\(\s*["']([^"']+)["']\s*\)/g, // import("x")
  /\bnew URL\(\s*["']([^"']+)["']\s*,\s*import\.meta\.url/g,
  /\bsrc=["']([^"']+)["']/g,             // a page's <script src="...">
];

function files(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    if (SKIP.has(e.name)) return [];
    const path = join(dir, e.name);
    return e.isDirectory() ? files(path) : /\.(ts|html)$/.test(e.name) ? [path] : [];
  });
}

test("the viewer reaches the engine only through its package", () => {
  const outside: string[] = [];
  for (const file of files(VIEWER)) {
    const text = readFileSync(file, "utf8");
    for (const pattern of PATTERNS) for (const [, spec] of text.matchAll(pattern)) {
      if (!spec.startsWith(".")) continue;
      const target = relative(VIEWER, resolve(dirname(file), spec));
      if (target.startsWith("..")) outside.push(`${relative(VIEWER, file)}: "${spec}"`);
    }
  }
  assert.deepEqual(outside, [], "import these from \"chunkmirage-web\" (or a subpath its package.json exports) instead");
});
