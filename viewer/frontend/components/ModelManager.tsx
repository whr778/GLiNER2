"use client";

import { useEffect, useMemo, useState } from "react";
import { addModel, getCatalog, refreshModels, removeModel } from "@/lib/api";
import { filterCatalog, uniqueSorted } from "@/lib/catalog";
import { lineageTree, warmStarted, type LineageNode } from "@/lib/lineage";
import { managedModelId } from "@/lib/models";
import type { CatalogEntry, ModelEntry } from "@/lib/types";

type Props = {
  models: ModelEntry[];
  setModels: (m: ModelEntry[]) => void;
  onClose: () => void;
  onUse?: (id: string) => void;
};

export default function ModelManager({ models, setModels, onClose, onUse }: Props) {
  const [path, setPath] = useState("");
  const [label, setLabel] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [catalog, setCatalog] = useState<CatalogEntry[]>([]);
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("");
  const [task, setTask] = useState("");
  const [warmOnly, setWarmOnly] = useState(false);
  const [view, setView] = useState<"tree" | "list">("tree");
  const [note, setNote] = useState<string | null>(null);

  async function loadCatalog() {
    setCatalog(await getCatalog());
  }

  useEffect(() => {
    loadCatalog().catch((e: any) => setErr(e.message || "catalog failed"));
  }, []);

  const languages = useMemo(
    () => uniqueSorted(catalog.flatMap((row) => row.languages ?? [])),
    [catalog],
  );
  const tasks = useMemo(
    () => uniqueSorted(catalog.flatMap((row) => row.tasks ?? [])),
    [catalog],
  );
  const shown = warmOnly
    ? warmStarted(filterCatalog(catalog, query, language, task))
    : filterCatalog(catalog, query, language, task);
  const tree = lineageTree(shown);

  async function add() {
    if (!path.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      setModels(await addModel(path.trim(), label.trim() || undefined));
      setPath("");
      setLabel("");
      await loadCatalog();
    } catch (e: any) {
      setErr(e.message || "add failed");
    } finally {
      setBusy(false);
    }
  }

  async function remove(p: string) {
    setBusy(true);
    setErr(null);
    try {
      setModels(await removeModel(p));
      await loadCatalog();
    } catch (e: any) {
      setErr(e.message || "remove failed");
    } finally {
      setBusy(false);
    }
  }

  async function refresh(one?: string, hub = false) {
    setBusy(true);
    setErr(null);
    setNote(null);
    try {
      const body = await refreshModels(one, hub);
      setModels(body.models ?? []);
      setCatalog(body.catalog?.length && one ? await getCatalog() : (body.catalog ?? await getCatalog()));
      const added = body.hub?.added?.length ?? 0;
      setNote(hub ? `Hub refresh added ${added} model(s).` : one ? "Model card read." : "Catalog refreshed.");
    } catch (e: any) {
      setErr(e.message || "refresh failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="backdrop" onClick={onClose} />
      <div className="modal card wide">
        <div className="row between">
          <h2>Manage models</h2>
          <button onClick={onClose}>Close</button>
        </div>

        <div className="field">
          <label>Add a model — HF repo id or a local checkpoint path</label>
          <input
            type="text"
            placeholder="fastino/gliner2-base-v1 or /path/to/checkpoint/best"
            value={path}
            onChange={(e) => setPath(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && add()}
          />
          <div className="row" style={{ marginTop: 6 }}>
            <input
              type="text"
              placeholder="label (optional)"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && add()}
            />
            <button className="primary" onClick={add} disabled={busy || !path.trim()}>Add</button>
          </div>
        </div>

        <div className="field">
          <label>Search the catalog by name, language, or task</label>
          <input
            type="text"
            placeholder="eb26a, events, zho…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="row" style={{ marginTop: 6 }}>
            <select value={language} onChange={(e) => setLanguage(e.target.value)}>
              <option value="">any language</option>
              {languages.map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
            <select value={task} onChange={(e) => setTask(e.target.value)}>
              <option value="">any task</option>
              {tasks.map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
            <button onClick={() => refresh(undefined, false)} disabled={busy}>Refresh catalog</button>
            <button onClick={() => refresh(undefined, true)} disabled={busy}>Refresh from Hub</button>
          </div>
          <div className="row" style={{ marginTop: 6 }}>
            <div className="toggle">
              <button type="button" className={view === "tree" ? "active" : ""} onClick={() => setView("tree")}>Lineage</button>
              <button type="button" className={view === "list" ? "active" : ""} onClick={() => setView("list")}>List</button>
            </div>
            <label className="hint" style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={warmOnly} onChange={(e) => setWarmOnly(e.target.checked)} />
              warm-started only
            </label>
          </div>
          <div className="hint" style={{ marginTop: 6 }}>
            Languages are the codes stored on the scored split. Tasks come from the shipped schema and the model card.
            Parent is the model card <span className="mono">base_model</span>. Refresh catalog to read it.
          </div>
          {err && <div className="error">{err}</div>}
          {note && <div className="hint">{note}</div>}
        </div>

        <div className="field">
          <label>Registered models ({shown.length})</label>
          {view === "tree" ? (
            <div className="lineage">
              {tree.map((node) => (
                <LineageBranch
                  key={node.id}
                  node={node}
                  depth={0}
                  models={models}
                  busy={busy}
                  onUse={onUse}
                  onRefresh={refresh}
                  onRemove={remove}
                />
              ))}
              {tree.length === 0 && <div className="empty">No models match.</div>}
            </div>
          ) : (
          <table>
            <tbody>
              {shown.map((row) => {
                const source = models.find((m) => managedModelId(m) === row.id)?.source ?? row.source;
                return (
                  <tr key={row.id}>
                    <td style={{ width: 92 }}><span className="hint">{source}</span></td>
                    <td>
                      <strong>{row.label}</strong>
                      <div className="hint mono" style={{ wordBreak: "break-all" }}>
                        {row.subfolder ? `${row.path} / ${row.subfolder}` : row.path}
                      </div>
                      <div className="hint">
                        {(row.tasks ?? []).join(", ") || "tasks unknown"}
                        {" · "}
                        {(row.languages ?? []).join(", ") || "languages unknown"}
                        {row.architecture ? ` · ${row.architecture}` : ""}
                        {row.parent ? ` · from ${row.parent}` : ""}
                      </div>
                      {row.error && <div className="hint">{row.error}</div>}
                    </td>
                    <td style={{ width: 210, textAlign: "right" }}>
                      <button onClick={() => onUse?.(row.id)} disabled={busy || !onUse}>Use</button>{" "}
                      <button onClick={() => refresh(row.id)} disabled={busy}>Refresh</button>{" "}
                      {source === "saved" ? (
                        <button onClick={() => remove(row.id)} disabled={busy}>Remove</button>
                      ) : (
                        <span className="hint">built-in</span>
                      )}
                    </td>
                  </tr>
                );
              })}
              {shown.length === 0 && (
                <tr><td colSpan={3}><div className="empty">No models match.</div></td></tr>
              )}
            </tbody>
          </table>
          )}
          <div className="hint" style={{ marginTop: 6 }}>
            <strong>default</strong>/<strong>discovered</strong> (local <span className="mono">out/**/best</span>) are always offered;
            only <strong>saved</strong> entries can be removed. Add or Refresh reads the model card and updates this catalog.
          </div>
        </div>
      </div>
    </>
  );
}

function LineageBranch({
  node,
  depth,
  models,
  busy,
  onUse,
  onRefresh,
  onRemove,
}: {
  node: LineageNode;
  depth: number;
  models: ModelEntry[];
  busy: boolean;
  onUse?: (id: string) => void;
  onRefresh: (one?: string) => void;
  onRemove: (id: string) => void;
}) {
  const row = node.row;
  const source = row
    ? models.find((m) => managedModelId(m) === row.id)?.source ?? row.source
    : null;
  return (
    <div className="lineage-node" style={{ marginLeft: depth * 16 }}>
      <div className="row between" style={{ alignItems: "flex-start", gap: 8 }}>
        <div>
          <strong>{node.label}</strong>
          {row?.warm_start && <span className="hint"> · warm start</span>}
          {!node.registered && <span className="hint"> · parent</span>}
          {row && (
            <>
              <div className="hint mono" style={{ wordBreak: "break-all" }}>
                {row.subfolder ? `${row.path} / ${row.subfolder}` : row.path}
              </div>
              <div className="hint">
                {(row.tasks ?? []).join(", ") || "tasks unknown"}
                {" · "}
                {(row.languages ?? []).join(", ") || "languages unknown"}
                {row.architecture ? ` · ${row.architecture}` : ""}
              </div>
              {row.error && <div className="hint">{row.error}</div>}
            </>
          )}
        </div>
        {row && (
          <div style={{ whiteSpace: "nowrap" }}>
            <button onClick={() => onUse?.(row.id)} disabled={busy || !onUse}>Use</button>{" "}
            <button onClick={() => onRefresh(row.id)} disabled={busy}>Refresh</button>{" "}
            {source === "saved" ? (
              <button onClick={() => onRemove(row.id)} disabled={busy}>Remove</button>
            ) : (
              <span className="hint">built-in</span>
            )}
          </div>
        )}
      </div>
      {node.children.map((child) => (
        <LineageBranch
          key={child.id}
          node={child}
          depth={depth + 1}
          models={models}
          busy={busy}
          onUse={onUse}
          onRefresh={onRefresh}
          onRemove={onRemove}
        />
      ))}
    </div>
  );
}
