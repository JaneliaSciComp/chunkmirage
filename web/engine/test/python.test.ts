// python.js keeps python/ as src/ has it, updating it in place, so two dev servers or builds
// started together never find a file of it missing or half written: a copy whose file is no
// longer run is removed, and a file that has not changed is not written again.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { copyPython, PYTHON } from "../python.js";

test("python/ is updated in place: a stale copy goes, an unchanged file is not written again", () => {
  copyPython();
  const fused = join(PYTHON, "chunkmirage", "fused.py");
  const written = statSync(fused).mtimeMs;
  const stale = join(PYTHON, "chunkmirage", "gone.py");
  writeFileSync(stale, "");
  assert.ok(copyPython() > 10);
  assert.equal(existsSync(stale), false);
  assert.equal(statSync(fused).mtimeMs, written);
});
