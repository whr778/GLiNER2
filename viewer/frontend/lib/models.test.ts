// Run: node --test lib/   (Node >= 23 runs TypeScript directly)
import { test } from "node:test";
import assert from "node:assert/strict";
import { managedModelId, mergeModelDefaults } from "./models.ts";
import { DEFAULT_OPTIONS } from "./types.ts";

test("a checkpoint without a subfolder is selected by its path", () => {
  assert.equal(managedModelId({ path: "fastino/gliner2-base-v1" }), "fastino/gliner2-base-v1");
  assert.equal(
    managedModelId({ path: "fastino/gliner2-large-v1", id: "fastino/gliner2-large-v1" }),
    "fastino/gliner2-large-v1",
  );
});

test("two epochs of one Hub repo stay separate entries", () => {
  const repo = "whr778/gliner2-eb22d-trace-epoch";
  const epoch1 = managedModelId({ path: repo, id: `${repo}@checkpoint-epoch-1` });
  const epoch2 = managedModelId({ path: repo, id: `${repo}@checkpoint-epoch-2` });
  assert.equal(epoch1, `${repo}@checkpoint-epoch-1`);
  assert.equal(epoch2, `${repo}@checkpoint-epoch-2`);
  assert.notEqual(epoch1, epoch2);
  assert.notEqual(epoch1, repo);
});

test("mergeModelDefaults resets previous model decode settings when the next model ships none", () => {
  const afterEb23a = mergeModelDefaults(
    { ...DEFAULT_OPTIONS, model: "whr778/gliner2-eb23a", device: "cpu", head_spans: true },
    { threshold: 0.9, chunk_size: 4096, chunk_overlap: 0, global_decode: true, per_head_thresholds: { event: 0.7 } },
    { record_threshold: 0.2, argument_threshold: 0.3, boundary: true },
  );
  assert.equal(afterEb23a.threshold, 0.9);
  assert.equal(afterEb23a.chunk_size, 4096);
  assert.equal(afterEb23a.chunk_overlap, 0);
  assert.equal(afterEb23a.global_decode, true);
  assert.deepEqual(afterEb23a.per_head_thresholds, { event: 0.7 });
  assert.equal(afterEb23a.record_threshold, 0.2);

  const afterBase = mergeModelDefaults(
    { ...afterEb23a, model: "fastino/gliner2-base-v1", merge_coreferent: "link" },
    null,
    null,
  );
  assert.equal(afterBase.threshold, 0.5);
  assert.equal(afterBase.chunk_size, 384);
  assert.equal(afterBase.chunk_overlap, 128);
  assert.equal(afterBase.global_decode, false);
  assert.equal(afterBase.per_head_thresholds, null);
  assert.equal(afterBase.record_threshold, null);
  assert.equal(afterBase.merge_coreferent, null);
  assert.equal(afterBase.device, "cpu");
  assert.equal(afterBase.head_spans, true);
});

test("mergeModelDefaults guards against null threshold in inference_defaults", () => {
  const out = mergeModelDefaults(DEFAULT_OPTIONS, { threshold: null as any }, null);
  assert.equal(out.threshold, 0.5);
});
