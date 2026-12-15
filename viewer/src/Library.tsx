import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeftRight,
  ArrowUpDown,
  Check,
  ChevronRight,
  Clock3,
  Columns2,
  FilePlus2,
  Folder,
  Layers3,
  LibraryBig,
  ListFilter,
  Search,
  Star,
  X,
} from "lucide-react";
import {
  initialFilters,
  relation,
  searchRows,
  type Filters,
  type Row,
} from "./catalog";
import { type Catalog, isFiltered } from "./useCatalog";
import { coverageHint } from "./format";

const format = (n?: number) => (n === undefined ? "—" : n.toLocaleString("en"));
const title = (r: Row) => r.name.replace(/\.lsmap$/i, "");
const views = [
  "All maps",
  "Same axes",
  "Complete",
  "Partial",
  "Thinking on",
  "Thinking off",
  "Strict",
  "Fast",
];
const sorts = [
  "Original order",
  "Recently added",
  "Name",
  "Seed",
  "Most answers",
  "Longest limit",
  "Longest answer",
];
const height = 62;

export function Library({
  catalog,
  active,
  compared,
  select,
  close,
  add,
  loading,
  error,
}: {
  catalog: Catalog;
  active: number;
  compared: number;
  select: (main: number, second?: number) => void;
  close: () => void;
  add: (files: File[]) => void;
  loading: boolean;
  error: string;
}) {
  const {
    items,
    models,
    groups,
    seeds,
    remaining,
    stars,
    toggle,
    recent,
    starCount,
    failed,
  } = catalog;
  const dialog = useRef<HTMLDialogElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const extra = useRef<HTMLInputElement>(null);
  const [pair, pairing] = useState(compared >= 0);
  const [first, primary] = useState(active);
  const [second, secondary] = useState(compared);
  const [slot, target] = useState<"A" | "B">("B");
  const [queries, update] = useState([initialFilters, initialFilters]);
  // Keep the 3D scene out of per-keystroke renders while the native dialog is open.
  const [browseFilters, edit] = useState(catalog.filters);
  const [cursor, highlight] = useState(-1);
  const [pendingPick, queuePick] = useState<number | "first">();
  const [offset, setOffset] = useState(0);
  const [pageSize, setPageSize] = useState(8);
  const [notice, explain] = useState("");
  const qIndex = slot === "A" ? 0 : 1;
  const options = pair ? queries[qIndex] : browseFilters;
  const pairedWith = pair && slot === "B" ? items[first] : undefined;
  const filtered = isFiltered(options);
  const detailed =
    !!options.outcome ||
    options.order === "Longest answer" ||
    /\btokens:/i.test(options.search);
  const { setScan, scan, waiting, unavailable } = catalog;
  const indexing = !failed && (remaining > 0 || (detailed && waiting > 0));
  useEffect(() => {
    if (detailed && !scan) setScan(true);
  }, [detailed, scan, setScan]);
  const compatible = (i: number, j: number) =>
    i !== j &&
    !!items[i]?.summary &&
    items[i].summary?.axes === items[j]?.summary?.axes;
  const valid = second >= 0 && compatible(first, second);
  const filteredRows = useMemo(() => {
    return searchRows(
      items,
      options,
      items[first]?.summary,
      stars,
      recent,
      pairedWith,
    );
  }, [items, pair, options, first, stars, recent, pairedWith]);
  const { results, approximate } = filteredRows;
  const available = useMemo(() => {
    if (!pairedWith) return null;
    const matches = items.filter(
      (row) =>
        row.i !== first &&
        row.summary &&
        row.summary.axes === pairedWith.summary?.axes,
    );
    const counts = new Map<string, number>();
    for (const row of matches)
      counts.set(row.category, (counts.get(row.category) ?? 0) + 1);
    return {
      length: matches.length,
      stars: matches.filter((r) => stars.has(r.file)).length,
      recent: matches.filter((r) => recent.includes(r.file)).length,
      counts,
    };
  }, [pairedWith, first, items, stars, recent]);
  const eligible = available?.length ?? items.length;
  const virtual = results.length > 80;
  const begin = virtual ? Math.max(0, Math.floor(offset / height) - 6) : 0;
  const end = virtual
    ? Math.min(results.length, begin + pageSize + 14)
    : results.length;
  const current = pair ? (slot === "A" ? first : second) : active;
  function toTop() {
    queuePick(undefined);
    highlight(-1);
    setOffset(0);
    scroll.current?.scrollTo(0, 0);
  }
  function focusSearch() {
    search.current?.focus();
    search.current?.select();
  }
  function change(patch: Partial<Filters>) {
    const value = { ...options, ...patch };
    if (pair) update((old) => old.map((v, i) => (i === qIndex ? value : v)));
    else edit(value);
    toTop();
    explain("");
  }
  function clear() {
    change(initialFilters);
    focusSearch();
  }
  function chooseSlot(value: "A" | "B") {
    target(value);
    toTop();
    focusSearch();
  }
  function switchTab(comparison: boolean) {
    pairing(comparison);
    target("B");
    explain("");
    toTop();
    focusSearch();
  }
  function apply() {
    if (valid && !loading) {
      if (!catalog.results.some((row) => row.i === first)) catalog.reset();
      select(first, second);
    }
  }
  function dismiss() {
    if (!pair) catalog.setFilters(browseFilters);
    close();
  }
  function pick(i: number) {
    if (loading || i < 0 || !items[i] || (pair && !items[i].summary)) return;
    if (!pair) {
      catalog.setFilters(browseFilters);
      select(i);
      return;
    }
    if (slot === "A") {
      if (i !== first) update((old) => [old[0], initialFilters]);
      primary(i);
      if (second >= 0 && !compatible(i, second)) {
        secondary(-1);
        explain(
          "Map B was cleared. Select a different map with the same axes.",
        );
      } else explain("");
      chooseSlot("B");
    } else if (compatible(first, i)) {
      secondary(i);
      explain("");
      highlight(results.findIndex((r) => r.i === i));
      search.current?.focus();
    }
  }
  function move(index: number) {
    const next = Math.max(0, Math.min(index, results.length - 1));
    highlight(next);
    const el = scroll.current;
    if (el) {
      const y = next * height;
      if (y < el.scrollTop) el.scrollTop = y;
      else if (y + height > el.scrollTop + el.clientHeight)
        el.scrollTop = y + height - el.clientHeight;
      setOffset(el.scrollTop);
    }
  }
  useLayoutEffect(() => {
    const el = dialog.current!,
      body = scroll.current!;
    el.showModal();
    focusSearch();
    const resize = () =>
      setPageSize(Math.max(1, Math.floor(body.clientHeight / height)));
    const observer = new ResizeObserver(resize);
    observer.observe(body);
    resize();
    const selected = results.findIndex((r) => r.i === current);
    if (selected >= 0 && (selected + 1) * height > body.clientHeight) {
      body.scrollTop = Math.max(0, selected * height - 2 * height);
      setOffset(body.scrollTop);
    }
    return () => {
      observer.disconnect();
      el.close();
    };
  }, []);
  useEffect(() => {
    if (offset > 0 && scroll.current && offset !== scroll.current.scrollTop)
      setOffset(scroll.current.scrollTop);
  }, [results.length, offset]);
  function confirm(entry?: Row) {
    if (!entry) return;
    if (pair && slot === "B" && entry.i === second && valid) apply();
    else pick(entry.i);
  }
  // A metadata search can initially have zero rows. Honor Enter once the list
  // settles, unless the user has left the field or changed the query.
  useEffect(() => {
    if (pendingPick === undefined || indexing) return;
    queuePick(undefined);
    if (failed || loading || document.activeElement !== search.current) return;
    confirm(
      pendingPick === "first"
        ? results[0]
        : results.find((r) => r.i === pendingPick),
    );
  }, [pendingPick, indexing, failed, loading, results]);
  function keyboard(e: React.KeyboardEvent<HTMLDialogElement>) {
    if (e.nativeEvent.isComposing || loading) return;
    const input = e.target === search.current;
    if (pendingPick !== undefined && e.key !== "Enter") {
      queuePick(undefined);
      if (e.key === "Escape") {
        e.preventDefault();
        return;
      }
    }
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && pair) {
      e.preventDefault();
      apply();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {
      e.preventDefault();
      focusSearch();
      return;
    }
    if (!input && !(e.target as HTMLElement).matches(".library-grid")) return;
    if (e.key === "Enter") {
      if (!input) return;
      e.preventDefault();
      const entry = results[cursor < 0 ? 0 : cursor];
      if (indexing && (!entry || (pair && entry.summary === undefined))) {
        queuePick(cursor >= 0 && entry ? entry.i : "first");
      } else {
        queuePick(undefined);
        confirm(entry);
      }
      return;
    }
    if (
      (e.ctrlKey || e.metaKey) &&
      e.key.toLowerCase() === "d" &&
      results[cursor]
    ) {
      e.preventDefault();
      toggle(results[cursor].file);
      return;
    }
    const keys: Record<string, number> = {
      ArrowDown: cursor + 1,
      ArrowUp: cursor < 0 ? results.length - 1 : cursor - 1,
      PageDown: cursor + pageSize,
      PageUp: cursor - pageSize,
    };
    if (!Object.hasOwn(keys, e.key) || !results.length) return;
    e.preventDefault();
    search.current?.focus();
    move(keys[e.key]);
  }
  const scope = (
    name: string,
    count: number,
    icon: React.ReactNode,
    active: boolean,
    choose: () => void,
  ) => (
    <button
      key={name}
      onClick={choose}
      className="scope"
      aria-pressed={active}
      title={name}
    >
      {icon}
      <span>{name}</span>
      <b>{format(count)}</b>
    </button>
  );
  const slotButton = (key: "A" | "B", index: number) => {
    const row = items[index];
    return (
      <button
        className="slot"
        aria-label={"Choose map " + key}
        aria-pressed={slot === key}
        onClick={() => chooseSlot(key)}
      >
        <b>{key}</b>
        <span>
          <strong>{row ? title(row) : "Choose a second map"}</strong>
          <small>
            {row
              ? [
                  row.category,
                  row.model,
                  row.summary?.seed !== undefined
                    ? "Seed " + row.summary.seed
                    : "",
                ]
                  .filter(Boolean)
                  .join(" · ")
              : "Only matching axes are shown"}
          </small>
        </span>
        <ChevronRight size={15} />
      </button>
    );
  };
  return (
    <dialog
      ref={dialog}
      className="library"
      aria-label="Map library"
      onKeyDown={keyboard}
      onCancel={(e) => {
        e.preventDefault();
        dismiss();
      }}
      onClick={(e) => {
        if (e.target === dialog.current) dismiss();
      }}
    >
      <section>
        <header className="chooser-header">
          <h3>
            <LibraryBig size={20} />
            Library <b>{format(items.length)}</b>
          </h3>
          <div className="segmented" role="group" aria-label="Library task">
            <button aria-pressed={!pair} onClick={() => switchTab(false)}>
              <Layers3 size={15} />
              Open one
            </button>
            <button aria-pressed={pair} onClick={() => switchTab(true)}>
              <Columns2 size={15} />
              Compare two
            </button>
          </div>
          <input
            hidden
            ref={extra}
            type="file"
            accept=".lsmap"
            multiple
            aria-label="Add local maps"
            onChange={(e) => {
              const incoming = Array.from(e.target.files ?? []);
              if (incoming.length) {
                add(incoming);
                change({ ...initialFilters, order: "Recently added" });
                explain("Added " + incoming.length + " files. Newest first.");
              }
              e.target.value = "";
            }}
          />
          <button
            className="action add-files"
            onClick={() => extra.current?.click()}
          >
            <FilePlus2 size={16} />
            Add files
          </button>
          <button className="icon" aria-label="Close library" onClick={dismiss}>
            <X size={18} />
          </button>
        </header>
        {pair && (
          <div className="pair-slots">
            {slotButton("A", first)}
            <button
              className="icon"
              title="Swap selected maps"
              disabled={!valid}
              onClick={() => {
                primary(second);
                secondary(first);
                update(([a, b]) => [b, a]);
                toTop();
                focusSearch();
              }}
            >
              <ArrowLeftRight size={16} />
            </button>
            {slotButton("B", second)}
            <button
              className="primary"
              disabled={!valid || loading}
              onClick={apply}
              title="Open comparison (Ctrl + Enter)"
            >
              Compare maps
              <ArrowLeftRight size={15} />
            </button>
          </div>
        )}
        <div className="chooser-work">
          <nav className="chooser-nav" aria-label="Collections">
            {scope(
              pairedWith ? "Compatible" : "All maps",
              eligible,
              <Layers3 size={15} />,
              !options.group && options.scope === "all",
              () => change({ scope: "all", group: "" }),
            )}
            {scope(
              "Starred",
              available?.stars ?? starCount,
              <Star size={15} />,
              options.scope === "stars",
              () => change({ scope: "stars", group: "" }),
            )}
            {scope(
              "Recent",
              available?.recent ??
                recent.filter((f) => items.some((r) => r.file === f)).length,
              <Clock3 size={15} />,
              options.scope === "recent",
              () => change({ scope: "recent", group: "" }),
            )}
            {!!groups.length && eligible > 0 && (
              <>
                <h4>Studies</h4>
                {groups
                  .filter(
                    ([group]) => !available || available.counts.has(group),
                  )
                  .map(([group, n]) =>
                    scope(
                      group,
                      available?.counts.get(group) ?? n,
                      <Folder size={14} />,
                      options.group === group,
                      () => change({ scope: "all", group }),
                    ),
                  )}
              </>
            )}
          </nav>
          <section className="chooser-list">
            <div className="chooser-controls">
              <label className="search library-query">
                <Search size={17} />
                <input
                  ref={search}
                  aria-label="Find a map"
                  autoComplete="off"
                  spellCheck={false}
                  placeholder="Search task, model, study or seed…"
                  value={options.search}
                  onChange={(e) => change({ search: e.target.value })}
                  onBlur={() => queuePick(undefined)}
                />
                {options.search ? (
                  <button
                    aria-label="Clear map search"
                    onClick={() => {
                      change({ search: "" });
                      focusSearch();
                    }}
                  >
                    <X size={15} />
                  </button>
                ) : (
                  <kbd>Ctrl F</kbd>
                )}
              </label>
              <div className="library-filters">
                <select
                  aria-label="Filter by model"
                  value={options.model}
                  onChange={(e) => change({ model: e.target.value })}
                >
                  <option value="">All models</option>
                  {models.map((m) => (
                    <option key={m}>{m}</option>
                  ))}
                </select>
                <select
                  aria-label="Filter by seed"
                  value={options.seed}
                  onChange={(e) => change({ seed: e.target.value })}
                >
                  <option value="">All seeds</option>
                  {seeds.map((seed) => (
                    <option key={seed} value={seed}>
                      Seed {seed}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Map filter"
                  value={options.filter}
                  onChange={(e) => change({ filter: e.target.value })}
                >
                  {views.map((v) => (
                    <option key={v} value={v}>
                      {v === "All maps" ? "All runs" : v}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Filter by outcome"
                  title="Filter by model answer grades or token limits. The viewer reads these locally on demand."
                  value={options.outcome}
                  onChange={(e) => change({ outcome: e.target.value })}
                >
                  <option value="">All outcomes</option>
                  {[
                    "Mixed verdicts",
                    "Failed answer",
                    "All pass",
                    "Has unrated",
                    "Hit token limit",
                  ].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
                <label className="library-sort">
                  <ArrowUpDown size={14} />
                  <select
                    aria-label="Sort maps"
                    value={options.order}
                    onChange={(e) => change({ order: e.target.value })}
                  >
                    {sorts.map((s) => (
                      <option key={s}>{s}</option>
                    ))}
                  </select>
                </label>
                <button
                  className="text-button"
                  disabled={!filtered}
                  onClick={clear}
                  title="Reset search, filters and order"
                >
                  Clear filters
                </button>
              </div>
              <div className="results-note" aria-live="polite">
                <span>
                  <strong>{format(results.length)}</strong>{" "}
                  {pair && slot === "B" ? "compatible " : ""}
                  {results.length === 1 ? "map" : "maps"}
                  {approximate.size > 0 && (
                    <em>
                      {" "}
                      · {format(approximate.size)} close{" "}
                      {approximate.size === 1 ? "match" : "matches"}
                    </em>
                  )}
                </span>
                {pendingPick !== undefined ? (
                  <span>Waiting for results · Esc to cancel</span>
                ) : detailed && waiting > 0 && !failed ? (
                  <span>Checking outcomes · {format(waiting)} left</span>
                ) : detailed && unavailable ? (
                  <span>
                    {format(unavailable)} outcome previews unavailable
                  </span>
                ) : remaining > 0 && !failed ? (
                  <span>Reading {format(remaining)} summaries…</span>
                ) : (
                  <span>
                    {pair
                      ? slot === "A"
                        ? "Choose the reference map"
                        : valid
                          ? relation(items[first], items[second]) ||
                            "Matching axes"
                          : "Select B to compare with A"
                      : "Try seed:71, task:he76 or limit:>=16k"}
                  </span>
                )}
              </div>
            </div>
            {(error || notice || failed) && (
              <div className="library-message" role="status">
                {error || notice || "Some previews are unavailable."}
              </div>
            )}
            <div className="table-header library-grid">
              <span>Map and model</span>
              <span>Seed</span>
              <span title="Longest recorded answer or configured token limit">
                {detailed ? "Longest" : "Limit"}
              </span>
              <span>Answers</span>
              <span>Coverage</span>
            </div>
            <div
              className="library-body"
              ref={scroll}
              onScroll={(e) => setOffset(e.currentTarget.scrollTop)}
            >
              {begin > 0 && (
                <div aria-hidden="true" style={{ height: height * begin }} />
              )}
              {results.slice(begin, end).map((row, idx) => {
                const { file, i, name, category, summary: s, model } = row;
                const selected = pair
                  ? first === i
                    ? "A"
                    : second === i
                      ? "B"
                      : ""
                  : active === i
                    ? "open"
                    : "";
                const star = stars.has(file);
                return (
                  <div
                    key={i}
                    style={{ height }}
                    className={
                      "library-row" +
                      (selected ? " current" : "") +
                      (cursor === begin + idx ? " cursor" : "")
                    }
                  >
                    <button
                      className="library-grid"
                      type="button"
                      aria-current={selected ? "true" : undefined}
                      title={name + (s?.question ? "\n" + s.question : "")}
                      disabled={loading || (pair && !s)}
                      onFocus={() => highlight(begin + idx)}
                      onClick={() => pick(i)}
                    >
                      <span className="library-title">
                        <strong>
                          {selected === "open" ? (
                            <Check size={14} />
                          ) : selected ? (
                            <b data-slot={selected}>{selected}</b>
                          ) : null}
                          {title(row)}
                          {pairedWith &&
                            relation(pairedWith, row).startsWith("Same") && (
                              <span className="related-label">
                                {relation(pairedWith, row)}
                              </span>
                            )}
                          {approximate.has(i) && <i title="Close match">≈</i>}
                        </strong>
                        <small>
                          {[
                            category,
                            s?.task && /^he\d+$/i.test(s.task)
                              ? s.task.toUpperCase()
                              : "",
                            model,
                            s?.mode,
                            s?.thinking === true
                              ? "Thinking"
                              : s?.thinking === false
                                ? "Thinking off"
                                : "",
                            detailed && row.outcomes
                              ? "Answers " +
                                row.outcomes.pass +
                                " pass · " +
                                row.outcomes.fail +
                                " fail" +
                                (row.outcomes.unrated
                                  ? " · " + row.outcomes.unrated + " unrated"
                                  : "")
                              : "",
                            s === null ? "Preview unavailable" : "",
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </small>
                      </span>
                      <span>{format(s?.seed)}</span>
                      <span>
                        {format(detailed ? row.outcomes?.longest : s?.limit)}
                      </span>
                      <span title={s ? format(s.regions) + " regions" : ""}>
                        {format(s?.answers)}
                      </span>
                      <span
                        className="library-state"
                        title={
                          s
                            ? s.points +
                              " parameter triples. " +
                              coverageHint(s.complete)
                            : ""
                        }
                      >
                        {s ? (
                          <>
                            <i className={s.complete ? "ok" : "partial"} />
                            {s.complete ? "Complete" : "Partial"}
                          </>
                        ) : (
                          "—"
                        )}
                      </span>
                    </button>
                    <button
                      className="star-toggle icon"
                      aria-label={"Star " + name}
                      title={star ? "Remove from starred" : "Add to starred"}
                      aria-pressed={star}
                      onClick={() => toggle(file)}
                    >
                      <Star size={15} fill={star ? "currentColor" : "none"} />
                    </button>
                  </div>
                );
              })}
              {end < results.length && (
                <div
                  aria-hidden="true"
                  style={{ height: height * (results.length - end) }}
                />
              )}
              {!results.length &&
                (!remaining || failed) &&
                (!detailed || !waiting || failed) && (
                  <div className="empty-library">
                    <ListFilter size={22} />
                    <strong>
                      {pairedWith && !eligible
                        ? "No other map has matching axes"
                        : options.scope === "stars" && !starCount
                          ? "No starred maps yet"
                          : "No maps match these filters"}
                    </strong>
                    <p>
                      {pairedWith && !eligible
                        ? "Choose another reference or add a file with the same three axes."
                        : options.scope === "stars" && !starCount
                          ? "Use the star beside a map to keep it here."
                          : "Try a shorter name or remove a filter."}
                    </p>
                    {filtered && (
                      <button className="text-button" onClick={clear}>
                        Show all results
                      </button>
                    )}
                  </div>
                )}
            </div>
          </section>
        </div>
        <footer className="library-foot">
          <span>
            <kbd>↑</kbd>
            <kbd>↓</kbd> Navigate
          </span>
          <span>
            <kbd>Enter</kbd>
            {pair ? "Select" : "Open"}
          </span>
          {pair && (
            <span>
              <kbd>Ctrl Enter</kbd> Compare
            </span>
          )}
          <span>
            <kbd>Esc</kbd> Close
          </span>
          <span>
            {loading
              ? "Opening…"
              : pair
                ? "Matching axes required"
                : "Select a row to open it"}
          </span>
        </footer>
      </section>
    </dialog>
  );
}
