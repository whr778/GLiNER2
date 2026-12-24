import { test } from "node:test";
import assert from "node:assert/strict";
import { lineageTree, warmStarted } from "./lineage.ts";
import type { CatalogEntry } from "./types.ts";

const rows: CatalogEntry[] = [
  {
    id: "whr778/gliner2-eb23a",
    path: "whr778/gliner2-eb23a",
    label: "eb23a",
    tasks: ["entities"],
    languages: ["eng"],
    parent: "jhu-clsp/mmBERT-base",
    encoder: "jhu-clsp/mmBERT-base",
    warm_start: false,
  },
  {
    id: "whr778/gliner2-casie-eb23a",
    path: "whr778/gliner2-casie-eb23a",
    label: "casie-eb23a",
    tasks: ["events"],
    languages: ["eng"],
    parent: "whr778/gliner2-eb23a",
    encoder: "jhu-clsp/mmBERT-base",
    warm_start: true,
  },
];

test("lineage tree nests a warm start under its parent", () => {
  const tree = lineageTree(rows);
  assert.deepEqual(tree.map((node) => node.id), ["jhu-clsp/mmBERT-base"]);
  assert.deepEqual(tree[0].children.map((node) => node.id), ["whr778/gliner2-eb23a"]);
  assert.deepEqual(tree[0].children[0].children.map((node) => node.id), ["whr778/gliner2-casie-eb23a"]);
});

test("warmStarted keeps only models whose card parent is not the encoder", () => {
  assert.deepEqual(warmStarted(rows).map((row) => row.id), ["whr778/gliner2-casie-eb23a"]);
});
