import { test } from "node:test";
import assert from "node:assert/strict";
import { filterCatalog } from "./catalog.ts";
import type { CatalogEntry } from "./types.ts";

const rows: CatalogEntry[] = [
  {
    id: "whr778/gliner2-eb23a",
    path: "whr778/gliner2-eb23a",
    label: "eb23a",
    tasks: ["entities", "events", "relations"],
    languages: ["eng", "spa", "zho"],
  },
  {
    id: "whr778/gliner2-casie-eb23a",
    path: "whr778/gliner2-casie-eb23a",
    label: "casie events",
    tasks: ["events"],
    languages: ["eng"],
    parent: "org/parent-extractor",
    encoder: "jhu-clsp/mmBERT-base",
    warm_start: true,
  },
];

test("catalog search matches a language code", () => {
  const hit = filterCatalog(rows, "zho", "", "");
  assert.deepEqual(hit.map((row) => row.id), ["whr778/gliner2-eb23a"]);
});

test("catalog search filters by task and language together", () => {
  const hit = filterCatalog(rows, "", "eng", "events");
  assert.equal(hit.length, 2);
  const onlyCasie = filterCatalog(rows, "casie", "eng", "events");
  assert.deepEqual(onlyCasie.map((row) => row.id), ["whr778/gliner2-casie-eb23a"]);
});

test("catalog search matches the model-card parent", () => {
  const hit = filterCatalog(rows, "parent-extractor", "", "");
  assert.deepEqual(hit.map((row) => row.id), ["whr778/gliner2-casie-eb23a"]);
});
