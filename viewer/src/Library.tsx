import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDownUp,
  Check,
  Columns2,
  LibraryBig,
  Search,
  X,
} from "lucide-react";
import Reader from "./reader.worker?worker&inline";

type Preview = {
  model: string;
  task: string;
  seed?: number;
  limit?: number;
  mode: "strict" | "fast";
  thinking: boolean | null;
  complete: boolean;
  answers: number;
  regions: number;
  axes: string;
  points: string;
};
const aliases = new Map(
  Object.entries({
    nanbeige: "Nanbeige4.3-3B",
    nanbeigeq6: "Nanbeige4.3-3B · Q6_K",
    nanbeigeq8: "Nanbeige4.3-3B · Q8_0",
    nanbeigebf16: "Nanbeige4.3-3B · BF16",
    qwen06: "Qwen3-0.6B",
    qwen06q8: "Qwen3-0.6B · Q8_0",
    qwen17: "Qwen3-1.7B",
    qwen4: "Qwen3-4B",
    qwen8: "Qwen3-8B",
    qwen30moe: "Qwen3-30B-A3B",
    qwen4_35b: "Qwen4-35B-A3B",
    qwen35hybrid: "Qwen3.5-2B",
    smol: "SmolLM2-360M",
    phi: "Phi-3.5 Mini",
    mistral: "Mistral-7B",
  }),
);
export const displayName = (alias: string) => aliases.get(alias) ?? alias;
const summaries = new WeakMap<File, Preview | null>();
const number = (n?: number) => (n === undefined ? "—" : n.toLocaleString("en"));

const filters = [
  "All maps",
  "Same axes",
  "Complete",
  "Partial",
  "Thinking on",
  "Thinking off",
  "Strict",
  "Fast",
];
function matches(
  info: Preview | null | undefined,
  filter: string,
  original?: Preview | null,
) {
  switch (filter) {
    case "Same axes":
      return !!info && info.axes === original?.axes;
    case "Complete":
      return info?.complete;
    case "Partial":
      return info?.complete === false;
    case "Thinking on":
      return info?.thinking === true;
    case "Thinking off":
      return info?.thinking === false;
    case "Strict":
      return info?.mode === "strict";
    case "Fast":
      return info?.mode === "fast";
    default:
      return true;
  }
}

// The collection owns the query and order, even while the dialog is closed.
export function useCatalog(files: File[], active: number) {
  const [search, query] = useState("");
  const [filter, apply] = useState("All maps");
  const [order, sort] = useState("Original order");
  const [group, change] = useState("");
  const [revision, refresh] = useState(0);
  const [failed, fail] = useState(false);
  const reset = () => {
    query("");
    apply("All maps");
    sort("Original order");
    change("");
  };
  useEffect(() => {
    reset();
    fail(false);
    if (files.length < 2) return;
    const rest = files.filter((f) => !summaries.has(f));
    if (!rest.length) return;
    const worker = new Reader();
    worker.onmessage = ({ data }) => {
      if (data.error) fail(true);
      if (data.batch) {
        data.batch.forEach((v: Preview | null, i: number) =>
          summaries.set(rest[i + data.offset], v),
        );
        refresh((x) => x + 1);
      }
      if (data.complete) worker.terminate();
    };
    worker.onerror = () => fail(true);
    worker.postMessage({ catalog: rest });
    return () => {
      worker.terminate();
    };
  }, [files]);
  const items = useMemo(
    () =>
      files.map((f, i) => {
        const split = f.name.indexOf(" · ");
        const category = split >= 0 ? f.name.slice(0, split) : "";
        const name = split >= 0 ? f.name.slice(split + 3) : f.name;
        return { i, name, category, summary: summaries.get(f) };
      }),
    [files, revision],
  );
  const groups = [...new Set(items.map((r) => r.category).filter(Boolean))];
  const original = items[active]?.summary;
  const remaining = items.filter((r) => r.summary === undefined).length;
  const results = useMemo(() => {
    const keys = search.trim().toLowerCase().split(/\s+/);
    const filtered = items.filter(({ name, category, summary: v }) => {
      if (group && category !== group) return false;
      if (!matches(v, filter, original)) return false;
      const text = [
        name,
        category,
        v?.task,
        v?.model,
        v && displayName(v.model),
        v?.seed,
        v?.limit,
        v?.mode,
      ]
        .join(" ")
        .toLowerCase();
      return keys.every((k) => text.includes(k));
    });
    if (order === "Name")
      filtered.sort((a, b) =>
        a.name.localeCompare(b.name, "en", { numeric: true }),
      );
    if (order === "Most answers")
      filtered.sort(
        (a, b) => (b.summary?.answers ?? 0) - (a.summary?.answers ?? 0),
      );
    if (order === "Longest limit")
      filtered.sort(
        (a, b) => (b.summary?.limit ?? 0) - (a.summary?.limit ?? 0),
      );
    if (order === "Seed")
      filtered.sort((a, b) => (a.summary?.seed ?? 0) - (b.summary?.seed ?? 0));
    return filtered;
  }, [items, order, search, group, filter, original]);
  return {
    items,
    groups,
    results,
    original,
    remaining,
    failed,
    search,
    query,
    filter,
    apply,
    order,
    sort,
    group,
    change,
    reset,
    filtered:
      !!search.trim() ||
      !!group ||
      filter !== "All maps" ||
      order !== "Original order",
    position: results.findIndex((r) => r.i === active),
  };
}

export function Library({
  catalog,
  active,
  select,
  close,
}: {
  catalog: ReturnType<typeof useCatalog>;
  active: number;
  select: (index: number, comparison: boolean) => void;
  close: () => void;
}) {
  const {
    items,
    groups,
    results,
    original,
    remaining,
    failed,
    filtered,
    reset,
    search,
    query,
    filter,
    apply,
    order,
    sort,
    group,
    change,
    position,
  } = catalog;
  const dialog = useRef<HTMLDialogElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const [limit, more] = useState(Math.max(80, position + 40));
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    const input = el.querySelector("input");
    input?.focus();
    input?.select();
    body.current
      ?.querySelector(".current")
      ?.scrollIntoView({ block: "nearest" });
    return () => el.close();
  }, []);
  function start() {
    more(80);
    body.current?.scrollTo(0, 0);
  }
  return (
    <dialog
      className="library"
      ref={dialog}
      aria-label="Map library"
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === dialog.current) close();
      }}
    >
      <section>
        <div className="between library-head">
          <h3>
            <LibraryBig size={19} /> Map library{" "}
            <span>
              {results.length} / {items.length}
            </span>
          </h3>
          <div className="flex">
            {filtered && (
              <button
                className="text-button"
                onClick={() => {
                  start();
                  reset();
                }}
              >
                Clear filters
              </button>
            )}
            <button className="icon" aria-label="Close library" onClick={close}>
              <X size={18} />
            </button>
          </div>
        </div>
        <div className="library-filters">
          <label className="search">
            <Search size={16} />
            <input
              autoFocus
              aria-label="Find a map"
              placeholder="Find a map, model or seed"
              value={search}
              onChange={(e) => {
                start();
                query(e.target.value);
              }}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  results.length &&
                  !e.nativeEvent.isComposing
                )
                  select(results[0].i, false);
                if (e.key === "ArrowDown") {
                  e.preventDefault();
                  body.current
                    ?.querySelector<HTMLButtonElement>(".library-grid")
                    ?.focus();
                }
              }}
            />
            {search && (
              <button
                aria-label="Clear map search"
                onClick={() => {
                  start();
                  query("");
                  dialog.current?.querySelector("input")?.focus();
                }}
              >
                <X size={14} />
              </button>
            )}
          </label>
          {!!groups.length && (
            <select
              value={group}
              aria-label="Study"
              onChange={(e) => {
                start();
                change(e.target.value);
              }}
            >
              <option value="">All studies</option>
              {groups.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          )}
          <select
            value={filter}
            aria-label="Map filter"
            onChange={(e) => {
              start();
              apply(e.target.value);
            }}
          >
            {filters.map((f) => (
              <option key={f}>{f}</option>
            ))}
          </select>
          <label className="library-sort">
            <ArrowDownUp size={13} />
            <select
              aria-label="Sort maps"
              value={order}
              onChange={(e) => {
                start();
                sort(e.target.value);
              }}
            >
              {[
                "Original order",
                "Name",
                "Seed",
                "Most answers",
                "Longest limit",
              ].map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="library-grid table-header">
          <span>Map</span>
          <span>Seed</span>
          <span>Limit</span>
          <span>Answers</span>
          <span>Coverage</span>
          <span></span>
        </div>
        <div
          className="library-body"
          ref={body}
          onKeyDown={(e) => {
            if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
            const row = (e.target as HTMLElement).closest(".library-row");
            if (!row) return;
            e.preventDefault();
            const next =
              e.key === "ArrowDown"
                ? row.nextElementSibling
                : row.previousElementSibling;
            if (next?.matches(".show-more"))
              (next as HTMLButtonElement).focus();
            else if (next)
              next.querySelector<HTMLButtonElement>(".library-grid")?.focus();
            else if (e.key === "ArrowUp")
              dialog.current?.querySelector("input")?.focus();
          }}
        >
          {results.slice(0, limit).map(({ i, name, category, summary: s }) => {
            const comparable = s && s.axes === original?.axes && active !== i;
            return (
              <div
                key={i}
                className={"library-row" + (active === i ? " current" : "")}
              >
                <button
                  className="library-grid"
                  onClick={() => select(i, false)}
                  aria-current={active === i ? "true" : undefined}
                >
                  <span className="library-title">
                    <strong title={name}>
                      {active === i && <Check size={14} />}
                      {name.replace(/\.lsmap$/i, "")}
                    </strong>
                    <small>
                      {[
                        category,
                        s && displayName(s.model),
                        s?.mode,
                        s?.thinking === true
                          ? "Thinking"
                          : s?.thinking === false
                            ? "Thinking off"
                            : "",
                        s === null ? "Preview unavailable" : "",
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </small>
                  </span>
                  <span>{number(s?.seed)}</span>
                  <span>{number(s?.limit)}</span>
                  <span title={s ? number(s.regions) + " regions" : ""}>
                    {number(s?.answers)}
                  </span>
                  <span
                    className="library-state"
                    title={s ? s.points + " parameter triples" : ""}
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
                  className="icon overlay-map"
                  aria-label={"Compare " + name}
                  title={
                    comparable
                      ? "Compare these maps"
                      : active === i
                        ? "Active map"
                        : "Identical axes required"
                  }
                  disabled={!comparable}
                  onClick={() => select(i, true)}
                >
                  <Columns2 size={16} />
                </button>
              </div>
            );
          })}
          {results.length > limit && (
            <button className="show-more" onClick={() => more((n) => n + 80)}>
              Show more maps
            </button>
          )}
          {!results.length && !remaining && <p>No maps match these filters.</p>}
        </div>
        <div className="library-foot">
          {failed
            ? "Preview unavailable. Open individual maps to verify them."
            : remaining
              ? "Reading " + remaining + " summaries…"
              : "Select a row to open it. Use ↑ ↓ and Enter, or compare maps with identical axes."}
        </div>
      </section>
    </dialog>
  );
}
