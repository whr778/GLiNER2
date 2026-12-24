export type Span = {
  text: string;
  confidence?: number;
  start?: number;
  end?: number;
};

// A span field may be a full span dict or a bare string (when spans are off).
export type SpanLike = Span | string;

export type EventMention = {
  triggers: SpanLike[];
  arguments: { role: string; entity: SpanLike }[];
};

// The flat, task-keyed result dict returned by /extract's `result`.
export type ExtractionResult = Record<string, any>;

export type Preset = {
  name: string;
  schema: Record<string, any>;
  source: string;
};

export type ModelEntry = {
  path: string;
  label: string;
  source?: string; // default | discovered | saved
  subfolder?: string;
  // repo@subfolder when a Hub repo holds more than one checkpoint.
  id?: string;
};

export type CatalogEntry = {
  id: string;
  path: string;
  label: string;
  source?: string | null;
  subfolder?: string;
  architecture?: string | null;
  word_splitter?: string | null;
  tasks: string[];
  languages: string[];
  open_vocab?: string[];
  inference_defaults?: Record<string, any> | null;
  card_title?: string | null;
  parent?: string | null;
  encoder?: string | null;
  warm_start?: boolean;
  error?: string | null;
};

export type ExtractOptions = {
  threshold: number;
  chunk_size: number;
  chunk_overlap: number;
  global_decode: boolean;
  beam_width: number;
  model?: string | null;
  device?: string; // auto | cpu | mps | cuda
  // Boundary models: the record (instance) gate and the argument (field) gate. null =
  // the model's own setting, which by default follows `threshold`.
  record_threshold?: number | null;
  argument_threshold?: number | null;
  // null = the checkpoint's record_merge_coreferent and threshold. Set only when the user overrides.
  merge_coreferent?: "off" | "args" | "link" | null;
  coref_threshold?: number | null;
  // null = the checkpoint's entity_coref_threshold. A number replaces it for this request.
  entity_coref_threshold?: number | null;
  // null = the checkpoint's argument-coref match, copy, and minimum score.
  argument_coref_match?: "strict" | "relaxed" | null;
  argument_coref_copy?: "all" | "canonical" | "gated" | "none" | null;
  argument_coref_min_score?: number | null;
  // Per-head thresholds from config.json inference_defaults; null = use scalar threshold across all heads.
  per_head_thresholds?: Record<string, number> | null;
  // Strip leading stopwords/articles from extracted spans.
  head_spans?: boolean;
  word_splitter?: string | null;
  include_coref?: boolean;
  link_arguments?: boolean;
  no_label_map?: boolean;
  tasks?: string | null;
};

export type CorefInfo = {
  record_merge_coreferent: string;
  record_coref_link: boolean;
  record_coref_link_threshold: number;
  entity_coref_link: boolean;
  entity_coref_threshold: number | null;
  record_argument_coref_match: string;
  record_argument_coref_copy: string;
  record_argument_coref_min_score: number;
  record_cluster_context: boolean;
};

export const DEFAULT_OPTIONS: ExtractOptions = {
  threshold: 0.5,
  chunk_size: 384,
  chunk_overlap: 128,
  global_decode: false,
  beam_width: 8,
  model: null,
  device: "auto",
  record_threshold: null,
  argument_threshold: null,
  merge_coreferent: null,
  coref_threshold: null,
  entity_coref_threshold: null,
  argument_coref_match: null,
  argument_coref_copy: null,
  argument_coref_min_score: null,
  per_head_thresholds: null,
  head_spans: false,
  word_splitter: null,
  include_coref: false,
  link_arguments: false,
  no_label_map: false,
  tasks: null,
};

export type ExtractResponse = {
  text: string;
  result: ExtractionResult;
  device?: string;
  // {category: {label sent: the model's trained spelling}} for labels the backend rewrote.
  label_map_applied?: Record<string, Record<string, string>>;
};
