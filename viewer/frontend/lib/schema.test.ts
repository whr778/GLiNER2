import { test } from "node:test";
import assert from "node:assert/strict";
import { pruneSchema, scaffoldSchema } from "./schema.ts";

test("scaffoldSchema expands open_vocab placeholders and drops the marker", () => {
  const out = scaffoldSchema({
    events: { Attack: ["Target"] },
    open_vocab: ["entities", "relations"],
  });
  assert.deepEqual(out, {
    events: { Attack: ["Target"] },
    entities: ["*"],
    relations: [],
  });
});

test("scaffoldSchema preserves concrete keys listed in open_vocab", () => {
  const out = scaffoldSchema({
    entities: ["Person"],
    open_vocab: ["entities"],
  });
  assert.deepEqual(out, { entities: ["Person"] });
});

test("pruneSchema removes empty dimensions and the open_vocab marker", () => {
  const out = pruneSchema({
    entities: ["*"],
    relations: [],
    events: {},
    classifications: [],
    structures: { report: { fields: [{ name: "dead" }] } },
    open_vocab: ["entities"],
  });
  assert.deepEqual(out, {
    entities: ["*"],
    structures: { report: { fields: [{ name: "dead" }] } },
  });
});
