import type { ExtractOptions, ModelEntry, Preset } from "./types";

const DECODE_FALLBACK = {
  threshold: 0.5,
  chunk_size: 384,
  chunk_overlap: 128,
  global_decode: false,
} as const;

// Reset per-model decode defaults before applying a newly selected checkpoint's
// inference_defaults and record_defaults, so settings from a previous model
// (like eb23a's threshold=0.9 / chunk_size=4096) never leak onto a model that
// ships no inference_defaults.
export function mergeModelDefaults(
  current: ExtractOptions,
  inferenceDefaults: Partial<ExtractOptions> | null | undefined,
  recordDefaults: { record_threshold: number | null; argument_threshold: number | null; boundary: boolean } | null | undefined,
): ExtractOptions {
  const inf = inferenceDefaults ?? {};
  return {
    ...current,
    threshold: typeof inf.threshold === "number" ? inf.threshold : DECODE_FALLBACK.threshold,
    chunk_size: typeof inf.chunk_size === "number" ? inf.chunk_size : DECODE_FALLBACK.chunk_size,
    chunk_overlap: typeof inf.chunk_overlap === "number" ? inf.chunk_overlap : DECODE_FALLBACK.chunk_overlap,
    global_decode: typeof inf.global_decode === "boolean" ? inf.global_decode : DECODE_FALLBACK.global_decode,
    per_head_thresholds: inf.per_head_thresholds ?? null,
    record_threshold: recordDefaults?.record_threshold ?? null,
    argument_threshold: recordDefaults?.argument_threshold ?? null,
    merge_coreferent: null,
    coref_threshold: null,
    entity_coref_threshold: null,
    argument_coref_match: null,
    argument_coref_copy: null,
    argument_coref_min_score: null,
  };
}

// The string a job sends to load one checkpoint. Two epochs of one Hub repo
// share `path` and differ by `id` (`path@subfolder`).
export function managedModelId(model: Pick<ModelEntry, "id" | "path">): string {
  return model.id ?? model.path;
}

// Map a model path to the corpus preset it was trained on, so selecting e.g.
// `out/fastino/gliner2-base-v1-casie/best` can auto-load the `corpus: casie`
// schema (the exact event types + roles that model expects).
//
// Data-driven, not format-assuming: each corpus preset carries the dataset name
// (`corpus: casie` -> `casie`); we match that token as a trailing path segment
// (`-casie/` or `-casie` at the end), longest token wins so `mendeley-ed` beats
// a stray `ed`.
export function matchCorpusPreset(modelPath: string, presets: Preset[]): Preset | null {
  let best: Preset | null = null;
  let bestLen = 0;
  for (const p of presets) {
    if (p.source !== "corpus") continue;
    const token = p.name.replace(/^corpus:\s*/, "");
    if (!token) continue;
    const esc = token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`[-/]${esc}(?:/|$)`, "i");
    if (re.test(modelPath) && token.length > bestLen) {
      best = p;
      bestLen = token.length;
    }
  }
  return best;
}
