import type { CatalogEntry } from "./types";

export type LineageNode = {
  id: string;
  label: string;
  registered: boolean;
  row?: CatalogEntry;
  children: LineageNode[];
};

function parentKey(row: CatalogEntry): string | null {
  const parent = (row.parent || "").trim();
  return parent || null;
}

export function lineageTree(rows: CatalogEntry[]): LineageNode[] {
  const byId = new Map(rows.map((row) => [row.id, row]));
  const nodes = new Map<string, LineageNode>();

  function ensure(id: string, label: string, row?: CatalogEntry): LineageNode {
    const existing = nodes.get(id);
    if (existing) {
      if (row && !existing.row) {
        existing.row = row;
        existing.registered = true;
        existing.label = row.label || existing.label;
      }
      return existing;
    }
    const node: LineageNode = {
      id,
      label,
      registered: Boolean(row),
      row,
      children: [],
    };
    nodes.set(id, node);
    return node;
  }

  for (const row of rows) {
    ensure(row.id, row.label || row.id, row);
  }

  const attached = new Set<string>();
  for (const row of rows) {
    const parent = parentKey(row);
    if (!parent || parent === row.id) continue;
    const parentRow = byId.get(parent);
    const parentNode = ensure(parent, parentRow?.label || parent, parentRow);
    const child = ensure(row.id, row.label || row.id, row);
    if (!parentNode.children.some((item) => item.id === child.id)) {
      parentNode.children.push(child);
    }
    attached.add(row.id);
  }

  const roots = [...nodes.values()].filter((node) => !attached.has(node.id));
  const sortNodes = (list: LineageNode[]) => {
    list.sort((a, b) => a.label.localeCompare(b.label));
    for (const node of list) sortNodes(node.children);
  };
  sortNodes(roots);
  return roots;
}

export function warmStarted(rows: CatalogEntry[]): CatalogEntry[] {
  return rows.filter((row) => row.warm_start);
}
