// pycall.ts: Turns runs one job at a time, whatever the jobs before it did.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Turns } from "../src/pycall.ts";

test("a job that fails does not stop the turns after it", async () => {
  const turns = new Turns();
  const failed = turns.run(() => { throw new Error("no"); });
  const next = turns.run(() => "yes");
  await assert.rejects(failed, /no/);
  assert.equal(await next, "yes");
});
