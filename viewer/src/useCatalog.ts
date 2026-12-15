import { useEffect, useMemo, useRef, useState } from "react";
import Reader from "./reader.worker?worker&inline";
import {
  indexRow,
  initialFilters,
  searchRows,
  type Preview,
  type Outcomes,
  type Row,
  type Filters,
} from "./catalog";

const summaries = new WeakMap<File, Preview | null>();
const outcomes = new WeakMap<File, Outcomes | null>();
const cachedRows = new WeakMap<File, Row>();
const collate = new Intl.Collator("en", { numeric: true });

export function useCatalog(files: File[], active: number) {
  const [filters, setFilters] = useState(initialFilters);
  const [stars, setStars] = useState<Set<File>>(new Set());
  const [recent, remember] = useState<File[]>([]);
  // Revisiting a recent map must not move it to the front of the list being paged.
  const [recentPage, keepRecent] = useState<File[]>([]);
  const navigationOrder = filters.scope === "recent" ? recentPage : recent;
  const [revision, refresh] = useState(0);
  const [failed, fail] = useState(false);
  const [scan, setScan] = useState(false);
  const previous = useRef<File[]>([]);
  function toggle(file: File) {
    setStars((old) => {
      const next = new Set(old);
      if (next.has(file)) next.delete(file);
      else next.add(file);
      return next;
    });
  }
  useEffect(() => {
    // Appending files keeps this collection's filters. Opening a new collection starts fresh.
    if (!previous.current.length || previous.current[0] !== files[0]) {
      setFilters(initialFilters);
      keepRecent([]);
      setScan(false);
      setStars(
        (current) =>
          new Set([...current].filter((file) => files.includes(file))),
      );
      remember((current) => current.filter((file) => files.includes(file)));
    }
    previous.current = files;
    fail(false);
  }, [files]);
  useEffect(() => {
    // Summaries go first. If requested, a separate pass reads two answer blocks at a time.
    let stop = false;
    let worker: Worker | undefined;
    function run(details: boolean) {
      if (stop) return;
      const rest = files.filter(
        (f) => !(details ? outcomes : summaries).has(f),
      );
      if (!rest.length) {
        if (!details && scan) run(true);
        return;
      }
      worker = new Reader();
      worker.onmessage = ({ data }) => {
        if (stop) return;
        if (data.error) fail(true);
        if (data.batch) {
          if (details)
            data.batch.forEach((v: Outcomes | null, i: number) =>
              outcomes.set(rest[i + data.offset], v),
            );
          else
            data.batch.forEach((v: Preview | null, i: number) =>
              summaries.set(rest[i + data.offset], v),
            );
          if (!pending) pending = window.setTimeout(flush, 75);
        }
        if (data.complete || data.error) {
          flush();
          worker?.terminate();
          if (data.complete && !details && scan) run(true);
        }
      };
      worker.onerror = () => {
        fail(true);
        worker?.terminate();
      };
      worker.postMessage({ catalog: rest, outcomes: details });
    }
    let pending = 0;
    function flush() {
      window.clearTimeout(pending);
      pending = 0;
      refresh((n) => n + 1);
    }
    run(false);
    return () => {
      stop = true;
      window.clearTimeout(pending);
      worker?.terminate();
    };
  }, [files, scan]);
  useEffect(() => {
    const file = files[active];
    if (file)
      remember((items) =>
        [file, ...items.filter((f) => f !== file)].slice(0, 20),
      );
  }, [files, active]);
  const data = useMemo(() => {
    const groups = new Map<string, number>(),
      models = new Set<string>(),
      seeds = new Set<number>();
    let waiting = 0,
      unavailable = 0;
    let starCount = 0,
      remaining = 0;
    const items = files.map((file, i) => {
      const s = summaries.get(file);
      let row = cachedRows.get(file);
      if (!row || row.i !== i || row.summary !== s) {
        row = indexRow(file, i, s);
        cachedRows.set(file, row);
      }
      const counts = outcomes.get(file);
      if (counts === undefined) waiting++;
      if (counts === null) unavailable++;
      if (counts !== row.outcomes) {
        row = { ...row, outcomes: counts };
        cachedRows.set(file, row);
      }
      if (!s && s !== null) remaining++;
      if (row.category)
        groups.set(row.category, (groups.get(row.category) ?? 0) + 1);
      if (row.model) models.add(row.model);
      if (s?.seed !== undefined) seeds.add(s.seed);
      if (stars.has(file)) starCount++;
      return row;
    });
    return {
      items,
      groups: [...groups],
      models: [...models].sort(collate.compare),
      seeds: [...seeds].sort((a, b) => a - b),
      starCount,
      waiting,
      unavailable,
      remaining,
    };
  }, [files, revision, stars]);
  const original = data.items[active]?.summary;
  const list = useMemo(
    () => searchRows(data.items, filters, original, stars, navigationOrder),
    [data.items, filters, original, stars, navigationOrder],
  );
  return {
    ...data,
    ...list,
    filters,
    setFilters: (next: Filters) => {
      if (next.scope === "recent" && filters.scope !== "recent")
        keepRecent(recent);
      setFilters(next);
    },
    scan,
    setScan,
    original,
    stars,
    toggle,
    recent: navigationOrder,
    failed,
    reset: () => setFilters(initialFilters),
    filtered: isFiltered(filters),
    position: list.results.findIndex((r) => r.i === active),
  };
}

export function isFiltered(f: Filters) {
  return Object.keys(initialFilters).some(
    (k) => f[k as keyof Filters] !== initialFilters[k as keyof Filters],
  );
}
export type Catalog = ReturnType<typeof useCatalog>;
