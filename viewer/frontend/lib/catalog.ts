import type { CatalogEntry } from "./types";

export function catalogHaystack(row: CatalogEntry): string {
  return [
    row.id,
    row.label,
    row.path,
    row.architecture,
    row.word_splitter,
    row.parent,
    row.encoder,
    ...(row.tasks ?? []),
    ...(row.languages ?? []),
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
}

export function filterCatalog(
  rows: CatalogEntry[],
  q: string,
  language: string,
  task: string,
): CatalogEntry[] {
  const query = q.trim().toLowerCase();
  const lang = language.trim().toLowerCase();
  const want = task.trim().toLowerCase();
  return rows.filter((row) => {
    if (lang && !(row.languages ?? []).some((item) => item.toLowerCase() === lang)) return false;
    if (want && !(row.tasks ?? []).some((item) => item.toLowerCase() === want)) return false;
    if (query && !catalogHaystack(row).includes(query)) return false;
    return true;
  });
}

export function uniqueSorted(values: string[]): string[] {
  return [...new Set(values.filter(Boolean))].sort((a, b) => a.localeCompare(b));
}
