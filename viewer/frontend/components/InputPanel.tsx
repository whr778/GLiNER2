"use client";

import { useEffect, useRef, useState } from "react";
import { importUrl, listDatasets, type DatasetFile } from "@/lib/api";
import { managedModelId } from "@/lib/models";
import type { CorefInfo, ExtractOptions, ExtractResponse, ModelEntry } from "@/lib/types";
import ModelCard from "./ModelCard";

type Props = {
  text: string;
  setText: (t: string) => void;
  options: ExtractOptions;
  setOptions: (o: ExtractOptions) => void;
  queueing: boolean;
  schemaLoading?: boolean; // a model's schema is being fetched; block a new ticket
  schemaError?: string | null;
  onQueue: () => void;
  source: "text" | "jsonl";
  setSource: (s: "text" | "jsonl") => void;
  dataset: string;
  setDataset: (path: string) => void;
  schemaMode: "gold" | "panel";
  setSchemaMode: (m: "gold" | "panel") => void;
  limit: string;
  setLimit: (n: string) => void;
  models: ModelEntry[];
  onManage: () => void;
  resultData: ExtractResponse | null;
  resultSchema?: Record<string, any> | null;
  onLoadResults: (snap: any) => void;
  coref?: CorefInfo | null;
};

function copySentence(mode: string): string {
  if (mode === "canonical") return "When the argument is a pronoun, the longest non-pronoun mention is added.";
  if (mode === "gated") return "Mentions at or above the minimum score are added.";
  if (mode === "none") return "The cluster index is recorded and no mention is added.";
  return "Every other mention in the cluster is added as an argument of the same role.";
}

function CorefLine({ coref }: { coref: CorefInfo }) {
  const link = coref.record_coref_link
    ? "The trigger link is trained."
    : "This checkpoint has no trigger link.";
  const merge = coref.record_merge_coreferent === "link"
    ? `Trigger merge is link at threshold ${coref.record_coref_link_threshold}. Extra triggers on one event are merged mentions. Arguments are the representative's.`
    : coref.record_merge_coreferent === "args"
      ? "Trigger merge is args. That joins triggers which share a high-scoring argument. It is not TriggerLink."
      : `Trigger merge is off. Each selected trigger is its own event. ${link}`;
  const copy = coref.record_argument_coref_copy || "all";
  const clusters = coref.entity_coref_link && coref.entity_coref_threshold != null
    ? ` Entity mention clustering is on at ${Number(coref.entity_coref_threshold).toFixed(2)}. Copy mode is ${copy}.`
    : coref.entity_coref_link
      ? ` Entity mention clustering is off until a cutoff is set. Copy mode is ${copy}.`
      : " This checkpoint has no entity mention link.";
  const context = coref.record_cluster_context
    ? " Record cluster context is on. Decode uses the entity-coref cutoff."
    : "";
  return (
    <div className="hint" style={{ marginBottom: 8 }}>
      {merge}{clusters}{context} Global decode joins overlapping trigger spans across windows. It is not TriggerLink.
    </div>
  );
}

export default function InputPanel({ text, setText, options, setOptions, queueing, schemaLoading, schemaError, onQueue, source, setSource, dataset, setDataset, schemaMode, setSchemaMode, limit, setLimit, models, onManage, resultData, resultSchema, onLoadResults, coref }: Props) {
  const [datasetQuery, setDatasetQuery] = useState("");
  const [datasets, setDatasets] = useState<DatasetFile[]>([]);
  const [datasetErr, setDatasetErr] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const loadRef = useRef<HTMLInputElement>(null);
  const [url, setUrl] = useState("");
  const [sourceName, setSourceName] = useState("");
  const [importing, setImporting] = useState(false);
  const [importErr, setImportErr] = useState<string | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [cardOpen, setCardOpen] = useState(false);
  const cardModel = options.model?.trim()
    || models.find((m) => m.source === "default")?.id
    || models.find((m) => m.source === "default")?.path
    || "";

  useEffect(() => {
    if (source !== "jsonl") return;
    let cancelled = false;
    const timer = setTimeout(() => {
      listDatasets(datasetQuery)
        .then((rows) => {
          if (cancelled) return;
          setDatasets(rows);
          setDatasetErr(null);
          if (rows.length === 1) setDataset(rows[0].path);
        })
        .catch((e) => { if (!cancelled) setDatasetErr(e.message); });
    }, 200);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [source, datasetQuery, setDataset]);

  async function handleFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) {
      setText(await file.text());
      setSourceName(file.name);
    }
    e.target.value = "";
  }

  // Load a previously-saved .results.json back into the viewer (client-side; no
  // model run). Restores the text, schema, options, and rendered results.
  async function handleLoadResults(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setLoadErr(null);
    try {
      const snap = JSON.parse(await file.text());
      if (typeof snap?.text !== "string" || !snap?.result || typeof snap.result !== "object") {
        setLoadErr("Not a saved results file (expected text + result).");
        return;
      }
      setSourceName(file.name.replace(/\.results\.json$/i, ".txt"));
      onLoadResults(snap);
    } catch {
      setLoadErr("Could not parse that file as JSON.");
    }
  }

  async function handleImport() {
    if (!url.trim()) return;
    setImporting(true);
    setImportErr(null);
    try {
      const res = await importUrl(url.trim());
      setText(res.text);
      setSourceName(deriveUrlName(url.trim()));
    } catch (err: any) {
      setImportErr(err.message || "import failed");
    } finally {
      setImporting(false);
    }
  }

  function stripExt(name: string): string {
    return name.replace(/\.[^./\\]+$/, "");
  }

  // A filename-ish slug for the imported URL, e.g. en.wikipedia.org_wiki_X.txt.
  function deriveUrlName(u: string): string {
    try {
      const parsed = new URL(u);
      const base = (parsed.hostname + parsed.pathname)
        .replace(/[^\w.-]+/g, "_")
        .replace(/_+/g, "_")
        .replace(/^_|_$/g, "");
      if (base) return base.slice(0, 80) + ".txt";
    } catch {
      /* not a URL */
    }
    return "text.txt";
  }

  // Base name (no extension) of the current input source: the uploaded file
  // name, the imported URL, or "text" when pasted from scratch.
  function baseName(): string {
    return sourceName ? stripExt(sourceName) || "text" : "text";
  }

  // Save `contents` via the native save-as picker (Chrome/Edge), or a normal
  // download (Firefox/Safari).
  async function saveToFile(name: string, contents: string, mime: string, ext: string, desc: string) {
    const picker = (window as any).showSaveFilePicker;
    if (picker) {
      try {
        const handle = await picker({
          suggestedName: name,
          types: [{ description: desc, accept: { [mime]: [ext] } }],
        });
        const writable = await handle.createWritable();
        await writable.write(contents);
        await writable.close();
        return;
      } catch (e: any) {
        if (e?.name === "AbortError") return; // user cancelled the dialog
        // any other error: fall through to the download fallback
      }
    }
    const blob = new Blob([contents], { type: `${mime};charset=utf-8` });
    const href = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = href;
    a.download = name;
    a.click();
    URL.revokeObjectURL(href);
  }

  function saveText() {
    if (!text.trim()) return;
    saveToFile(baseName() + ".txt", text, "text/plain", ".txt", "Text");
  }

  function saveResults() {
    if (!resultData) return;
    // Self-contained snapshot: text + schema + options + result, so "Load
    // results" restores the full view (incl. the schema-driven tabs).
    const snapshot = {
      text: resultData.text,
      schema: resultSchema ?? undefined,
      options,
      result: resultData.result,
    };
    saveToFile(
      baseName() + ".results.json",
      JSON.stringify(snapshot, null, 2),
      "application/json",
      ".json",
      "Results JSON",
    );
  }

  const set = <K extends keyof ExtractOptions>(k: K, v: ExtractOptions[K]) =>
    setOptions({ ...options, [k]: v });

  return (
    <div className="card">
      <h2>New job</h2>
      <div className="toggle" style={{ marginBottom: 10 }}>
        <button type="button" className={source === "text" ? "active" : ""} onClick={() => setSource("text")}>Text</button>
        <button type="button" className={source === "jsonl" ? "active" : ""} onClick={() => setSource("jsonl")}>JSONL</button>
      </div>
      {source === "text" ? (
      <textarea
        rows={9}
        placeholder="Paste text to analyze…"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      ) : (
      <div className="field">
        <label>Dataset under data/</label>
        <input
          type="text"
          placeholder="casie_off.test"
          value={datasetQuery}
          onChange={(e) => setDatasetQuery(e.target.value)}
        />
        <select style={{ marginTop: 8 }} value={dataset} onChange={(e) => setDataset(e.target.value)}>
          <option value="">{datasets.length ? `${datasets.length} file(s)` : "no match"}</option>
          {dataset && !datasets.some((d) => d.path === dataset) && (
            <option value={dataset}>{dataset}</option>
          )}
          {datasets.map((d) => (
            <option key={d.path} value={d.path}>{d.path} ({(d.bytes / 1024).toFixed(0)} KB)</option>
          ))}
        </select>
        {datasetErr && <div className="error">{datasetErr}</div>}
        <div className="field">
          <label>Schema</label>
          <select value={schemaMode} onChange={(e) => setSchemaMode(e.target.value as "gold" | "panel")}>
            <option value="gold">Each record's own gold labels (evaluation)</option>
            <option value="panel">The schema on this screen</option>
          </select>
        </div>
        <div className="field">
          <label>First N records (blank = the whole file)</label>
          <input type="number" min={1} value={limit} onChange={(e) => setLimit(e.target.value)} />
        </div>
        <div className="hint">
          Writes an infer.py JSONL with spans, then this job opens in Predictions vs gold.
          A long file on MPS keeps memory for every new length. CPU is the safe device here.
          {schemaMode === "gold" ? " The schema below is not sent." : ""}
        </div>
      </div>
      )}

      {source === "text" && <div className="field row">
        <button type="button" onClick={() => fileRef.current?.click()}>Upload .txt</button>
        <button type="button" onClick={saveText} disabled={!text.trim()} title="Save the current text to a file">Save text…</button>
        <button type="button" onClick={saveResults} disabled={!resultData} title="Save the extracted results as <input>.results.json">Save results…</button>
        <button type="button" onClick={() => loadRef.current?.click()} title="Load a saved <input>.results.json back into the viewer">Load results…</button>
        <input ref={fileRef} type="file" accept=".txt,text/plain" hidden onChange={handleFile} />
        <input ref={loadRef} type="file" accept=".json,application/json" hidden onChange={handleLoadResults} />
        <span className="spacer" />
        <span className="hint">{text.length.toLocaleString()} chars</span>
      </div>}
      {loadErr && source === "text" && <div className="error">{loadErr}</div>}

      {source === "text" && <div className="field">
        <label>Import from URL</label>
        <div className="row">
          <input
            type="text"
            placeholder="https://example.com/article"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleImport()}
          />
          <button type="button" onClick={handleImport} disabled={importing || !url.trim()}>
            {importing ? "Importing…" : "Import"}
          </button>
        </div>
        {importErr && <div className="error">{importErr}</div>}
      </div>}

      <details className="field">
        <summary className="hint" style={{ cursor: "pointer" }}>Options</summary>
        <div className="field">
          <label>Threshold: {options.threshold.toFixed(2)}</label>
          <input
            type="range" min={0} max={1} step={0.05}
            value={options.threshold}
            onChange={(e) => setOptions({ ...options, threshold: parseFloat(e.target.value), per_head_thresholds: null })}
          />
          {options.per_head_thresholds && Object.keys(options.per_head_thresholds).length > 0 && (
            <div className="hint" style={{ marginTop: 4 }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={true}
                  onChange={() => set("per_head_thresholds", null)}
                />
                Per-head thresholds (from config.json):{" "}
                {Object.entries(options.per_head_thresholds)
                  .map(([k, v]) => `${k}=${Number(v).toFixed(2)}`)
                  .join(", ")}
              </label>
            </div>
          )}
        </div>
        <div className="field">
          <label>Word splitter override (blank = checkpoint)</label>
          <input
            type="text"
            placeholder="segmented:*"
            value={options.word_splitter ?? ""}
            onChange={(e) => set("word_splitter", e.target.value || null)}
            onBlur={(e) => set("word_splitter", e.target.value.trim() || null)}
          />
        </div>
        <div className="field">
          <label>Tasks filter (blank = the schema on this screen)</label>
          <input
            type="text"
            placeholder="entities,events"
            value={options.tasks ?? ""}
            onChange={(e) => set("tasks", e.target.value || null)}
            onBlur={(e) => set("tasks", e.target.value.trim() || null)}
          />
        </div>
        <div className="field row">
          <input
            id="include-coref" type="checkbox"
            style={{ width: "auto" }}
            checked={Boolean(options.include_coref)}
            onChange={(e) => set("include_coref", e.target.checked)}
          />
          <label htmlFor="include-coref" style={{ margin: 0 }}>
            Include in-engine coref clusters
          </label>
        </div>
        <div className="field row">
          <input
            id="link-arguments" type="checkbox"
            style={{ width: "auto" }}
            checked={Boolean(options.link_arguments)}
            onChange={(e) => set("link_arguments", e.target.checked)}
          />
          <label htmlFor="link-arguments" style={{ margin: 0 }}>
            Link event arguments to entities
          </label>
        </div>
        <div className="field row">
          <input
            id="no-label-map" type="checkbox"
            style={{ width: "auto" }}
            checked={Boolean(options.no_label_map)}
            onChange={(e) => set("no_label_map", e.target.checked)}
          />
          <label htmlFor="no-label-map" style={{ margin: 0 }}>
            Send labels as typed (skip the checkpoint label map)
          </label>
        </div>
        <div className="field row">
          <input
            id="head-spans" type="checkbox"
            style={{ width: "auto" }}
            checked={Boolean(options.head_spans)}
            onChange={(e) => set("head_spans", e.target.checked)}
          />
          <label htmlFor="head-spans" style={{ margin: 0 }}>
            Head spans (strip leading stopwords / articles)
          </label>
        </div>
        {(["record_threshold", "argument_threshold"] as const).map((key) => {
          const label = key === "record_threshold" ? "Record (instance) gate" : "Argument gate";
          const value = options[key];
          return (
            <div className="field" key={key}>
              <label>
                <input
                  type="checkbox" style={{ width: "auto", marginRight: 6 }}
                  checked={value != null}
                  onChange={(e) => set(key, e.target.checked ? options.threshold : null)}
                />
                {label}: {value != null ? value.toFixed(2) : "follows threshold"}
              </label>
              {value != null && (
                <input
                  type="range" min={0} max={1} step={0.05}
                  value={value}
                  onChange={(e) => set(key, parseFloat(e.target.value))}
                />
              )}
            </div>
          );
        })}
        <div className="hint">
          Boundary models only. The record gate decides which event/record instances exist; the
          argument gate decides which arguments fill them. Unchecked, both follow the threshold.
        </div>
        <div className="field row">
          <input
            id="gd" type="checkbox"
            style={{ width: "auto" }}
            checked={options.global_decode}
            onChange={(e) => set("global_decode", e.target.checked)}
          />
          <label htmlFor="gd" style={{ margin: 0 }}>
            Global decode (cross-window event assembly for long docs)
          </label>
        </div>
        <div className="field">
          <label>Device</label>
          <select value={options.device ?? "auto"} onChange={(e) => set("device", e.target.value)}>
            <option value="auto">auto (CUDA → MPS → CPU)</option>
            <option value="cpu">cpu</option>
            <option value="mps">mps (Apple Silicon GPU)</option>
            <option value="cuda">cuda (NVIDIA GPU)</option>
          </select>
          <div className="hint">
            For many-label event models, cpu is often much faster than mps (which has
            high per-op overhead). Unavailable devices fall back to auto.
          </div>
        </div>
        {coref?.record_coref_link && (
          <div className="field">
            <label>
              <input
                type="checkbox" style={{ width: "auto", marginRight: 6 }}
                checked={options.merge_coreferent != null}
                onChange={(e) => {
                  setOptions({
                    ...options,
                    merge_coreferent: e.target.checked ? "off" : null,
                    coref_threshold: e.target.checked ? options.coref_threshold : null,
                  });
                }}
              />
              Override trigger merge
            </label>
            {options.merge_coreferent != null && (
              <>
                <select
                  value={options.merge_coreferent}
                  onChange={(e) => set("merge_coreferent", e.target.value as "off" | "args" | "link")}
                >
                  <option value="off">off</option>
                  <option value="args">args</option>
                  <option value="link">link</option>
                </select>
                {options.merge_coreferent === "args" && (
                  <div className="hint">
                    Args joins triggers that share a high-scoring argument. It is not TriggerLink.
                  </div>
                )}
                {options.merge_coreferent === "link" && (
                  <label>
                    <input
                      type="checkbox" style={{ width: "auto", marginRight: 6 }}
                      checked={options.coref_threshold != null}
                      onChange={(e) => set("coref_threshold", e.target.checked ? (coref.record_coref_link_threshold ?? 0.5) : null)}
                    />
                    Link threshold: {options.coref_threshold != null ? options.coref_threshold.toFixed(2) : "checkpoint"}
                  </label>
                )}
                {options.merge_coreferent === "link" && options.coref_threshold != null && (
                  <input
                    type="range" min={0} max={1} step={0.05}
                    value={options.coref_threshold}
                    onChange={(e) => set("coref_threshold", parseFloat(e.target.value))}
                  />
                )}
                {options.merge_coreferent === "off" && (
                  <div className="hint">Trigger merge is off for this request.</div>
                )}
                {options.merge_coreferent === "link" && (
                  <div className="hint">
                    Link merges same-type triggers at the threshold. Arguments stay the representative&apos;s.
                    The checkpoint value is used when the threshold box is unchecked.
                  </div>
                )}
              </>
            )}
          </div>
        )}
        {coref?.entity_coref_link && (
          <div className="field">
            <label>
              <input
                type="checkbox" style={{ width: "auto", marginRight: 6 }}
                checked={options.entity_coref_threshold != null}
                onChange={(e) => set(
                  "entity_coref_threshold",
                  e.target.checked ? (coref.entity_coref_threshold ?? 0.5) : null,
                )}
              />
              Override entity-cluster cutoff
              {options.entity_coref_threshold != null ? `: ${options.entity_coref_threshold.toFixed(2)}` : ""}
            </label>
            {options.entity_coref_threshold != null && (
              <input
                type="range" min={0} max={1} step={0.05}
                value={options.entity_coref_threshold}
                onChange={(e) => set("entity_coref_threshold", parseFloat(e.target.value))}
              />
            )}
            <label>
              Argument match
              <select
                value={options.argument_coref_match ?? ""}
                onChange={(e) => set(
                  "argument_coref_match",
                  (e.target.value || null) as ExtractOptions["argument_coref_match"],
                )}
              >
                <option value="">checkpoint ({coref.record_argument_coref_match || "strict"})</option>
                <option value="strict">strict</option>
                <option value="relaxed">relaxed</option>
              </select>
            </label>
            <label>
              Argument copy
              <select
                value={options.argument_coref_copy ?? ""}
                onChange={(e) => set(
                  "argument_coref_copy",
                  (e.target.value || null) as ExtractOptions["argument_coref_copy"],
                )}
              >
                <option value="">checkpoint ({coref.record_argument_coref_copy || "all"})</option>
                <option value="all">all</option>
                <option value="canonical">canonical</option>
                <option value="gated">gated</option>
                <option value="none">none</option>
              </select>
            </label>
            <label>
              <input
                type="checkbox" style={{ width: "auto", marginRight: 6 }}
                checked={options.argument_coref_min_score != null}
                onChange={(e) => set(
                  "argument_coref_min_score",
                  e.target.checked ? (coref.record_argument_coref_min_score ?? 0) : null,
                )}
              />
              Minimum score: {options.argument_coref_min_score != null
                ? options.argument_coref_min_score.toFixed(2)
                : `checkpoint (${Number(coref.record_argument_coref_min_score ?? 0).toFixed(2)})`}
            </label>
            {options.argument_coref_min_score != null && (
              <input
                type="range" min={0} max={1} step={0.05}
                value={options.argument_coref_min_score}
                onChange={(e) => set("argument_coref_min_score", parseFloat(e.target.value))}
              />
            )}
            <div className="hint">
              {options.entity_coref_threshold == null
                ? `Cutoff stays the checkpoint's${coref.entity_coref_threshold != null ? ` (${Number(coref.entity_coref_threshold).toFixed(2)})` : ""}.`
                : "This cutoff replaces the checkpoint's for this request."}{" "}
              Match is {options.argument_coref_match ?? coref.record_argument_coref_match ?? "strict"}. Copy is {options.argument_coref_copy ?? coref.record_argument_coref_copy ?? "all"}. {copySentence(options.argument_coref_copy ?? coref.record_argument_coref_copy ?? "all")} The minimum score applies when copy is gated.
            </div>
          </div>
        )}
        <div className="field">
          <label>Model (blank = server default)</label>
          <div className="row">
            <select
              value={options.model ?? ""}
              onChange={(e) => set("model", e.target.value || null)}
            >
              <option value="">server default</option>
              {!!options.model && !models.some((m) => managedModelId(m) === options.model) && (
                <option value={options.model}>{options.model}</option>
              )}
              {models.map((m) => {
                const id = managedModelId(m);
                return <option key={id} value={id}>{m.label}</option>;
              })}
            </select>
            <button type="button" onClick={onManage} title="Manage models">Manage</button>
            <button
              type="button"
              onClick={() => setCardOpen(true)}
              disabled={!cardModel}
              title="Metrics stored with this checkpoint"
            >
              Model card
            </button>
          </div>
          <div className="hint">Most recently used first. Used models are remembered; local checkpoints are auto-discovered.</div>
        </div>
      </details>
      {cardOpen && cardModel && (
        <ModelCard model={cardModel} onClose={() => setCardOpen(false)} />
      )}

      {coref && <CorefLine coref={coref} />}
      <div className="field row between">
        <span className="hint">
          {source === "text" && !text.trim()
            ? "Paste text, then Queue job."
            : source === "jsonl" && !dataset
              ? "Choose a JSONL file, then Queue job."
              : schemaLoading
                ? "Loading this model's decode settings."
                : schemaError
                  ? "Could not read this model's config.json; choose another model or fix its path."
                  : "Returns a ticket. One model runs at a time."}
        </span>
        <button
          className="primary"
          onClick={onQueue}
          disabled={queueing || schemaLoading || !!schemaError || (source === "text" ? !text.trim() : !dataset)}
        >
          {queueing ? "Queuing…" : "Queue job"}
        </button>
      </div>
    </div>
  );
}
