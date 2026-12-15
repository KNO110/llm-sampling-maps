import { useRef, useState, type RefObject } from "react";
import {
  ArrowLeft,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Download,
  FileBox,
  FolderOpen,
  Layers,
  LibraryBig,
  ListFilter,
  X,
} from "lucide-react";
import { format } from "./format";
import type { Catalog } from "./useCatalog";

type NavigationProps = {
  catalog: Catalog;
  loading: boolean;
  jumpButton: RefObject<HTMLButtonElement | null>;
  go: (index: number) => void;
};

function MapStepper({ catalog, loading, jumpButton, go }: NavigationProps) {
  const { position, results, items } = catalog;
  const [entry, edit] = useState<string>();
  const [invalid, warn] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const current = position >= 0 ? position + 1 : 0;
  const total = results.length;
  // The number of digits depends only on the collection, never the active row or filter.
  const digits = Math.max(3, format(items.length).length);
  function close() {
    edit(undefined);
    warn(false);
  }
  function finish() {
    close();
    requestAnimationFrame(() =>
      jumpButton.current?.focus({ preventScroll: true }),
    );
  }
  function submit() {
    const value = entry?.trim() || "";
    const n = Number(value.replaceAll(",", ""));
    if (!/^(?:\d+|\d{1,3}(?:,\d{3})+)$/.test(value) || n < 1 || n > total) {
      warn(true);
      input.current?.select();
      return;
    }
    finish();
    if (n !== current) go(n - 1);
  }
  return (
    <div className="map-stepper" aria-label="Map navigation" role="group">
      <button
        className="icon"
        title="Previous map"
        aria-label="Previous map"
        aria-keyshortcuts="["
        disabled={loading || position <= 0}
        onClick={() => go(position - 1)}
      >
        <ChevronLeft />
      </button>
      <div className="map-counter" style={{ width: digits * 2 + 5 + "ch" }}>
        {entry === undefined ? (
          <button
            className="position"
            ref={jumpButton}
            aria-live="polite"
            aria-keyshortcuts="G"
            aria-label={
              current
                ? "Map " +
                  format(current) +
                  " of " +
                  format(total) +
                  ". Jump to number"
                : "Outside filter"
            }
            title={
              current
                ? "Jump to map number (G)"
                : "This map is outside the current filter"
            }
            disabled={!total}
            aria-disabled={loading || !total}
            onClick={() => {
              if (!loading) edit(current ? String(current) : "");
            }}
          >
            {current ? (
              <>
                <b>{format(current)}</b> <small>of</small>{" "}
                <span>{format(total)}</span>
              </>
            ) : (
              <em>Outside filter</em>
            )}
          </button>
        ) : (
          <div className="jump-entry">
            <input
              ref={input}
              type="text"
              inputMode="numeric"
              autoFocus
              autoComplete="off"
              aria-label="Map number"
              aria-invalid={invalid}
              aria-describedby="jump-hint"
              value={entry}
              onFocus={(event) => event.currentTarget.select()}
              onChange={(event) => {
                edit(event.target.value);
                warn(false);
              }}
              onBlur={close}
              onKeyDown={(event) => {
                if (event.nativeEvent.isComposing) return;
                if (event.key === "Escape") {
                  event.preventDefault();
                  finish();
                }
                if (event.key === "Enter") {
                  event.preventDefault();
                  submit();
                }
              }}
            />
            <small>of</small>
            <span>{format(total)}</span>
            <div
              id="jump-hint"
              className="jump-hint"
              role={invalid ? "alert" : "status"}
            >
              {invalid
                ? "Enter a number from 1 to " + format(total)
                : catalog.filtered
                  ? "Jump within results · Enter to open"
                  : "Enter to open · Esc to cancel"}
            </div>
          </div>
        )}
      </div>
      <button
        className="icon"
        title="Next map"
        aria-label="Next map"
        aria-keyshortcuts="]"
        disabled={loading || position + 1 >= total}
        onClick={() => go(position + 1)}
      >
        <ChevronRight />
      </button>
    </div>
  );
}

type BarProps = NavigationProps & {
  name?: string;
  task?: string;
  browse: () => void;
  inspect: () => void;
  back?: () => void;
  examples?: () => void;
  guide: () => void;
  openFiles: () => void;
  exportSelection: () => void;
};

export function TopBar({
  name,
  task,
  browse,
  inspect,
  back,
  examples,
  guide,
  openFiles,
  exportSelection,
  ...nav
}: BarProps) {
  const { catalog, loading } = nav;
  const split = name?.indexOf(" · ") ?? -1;
  const study =
    split > 0
      ? name?.slice(0, split)
      : task && /^he\d+$/i.test(task)
        ? "HumanEval " + task.slice(2)
        : task === "schedule"
          ? "Job scheduling"
          : task === "ledger"
            ? "Versioned ledger"
            : task === "ratio"
              ? "Water tank"
              : "Current map";
  return (
    <header className="topbar">
      <div className="brand">
        <div className="logo">
          <Layers size={22} strokeWidth={2.2} />
        </div>
        <h1>LLM Sampling Maps</h1>
      </div>
      <div className="active-document">
        {back && (
          <button
            className="icon return-maps"
            disabled={loading}
            onClick={back}
            title="Return to my maps"
            aria-label="Return to my maps"
          >
            <ArrowLeft />
          </button>
        )}
        {name && (
          <button
            className="filename"
            onClick={inspect}
            title={name + "\nInspect map metadata"}
            aria-haspopup="dialog"
          >
            <FileBox size={17} />
            <small>{study}</small>
            <span>{split > 0 ? name.slice(split + 3) : name}</span>
          </button>
        )}
      </div>
      {catalog.items.length > 0 && (
        <nav className="collection-nav" aria-label="Map collection">
          {catalog.filtered && (
            <button
              className="reset-filters"
              onClick={catalog.reset}
              title="Reset library filters"
              aria-label="Reset library filters"
            >
              <ListFilter size={15} />
              <X size={12} />
            </button>
          )}
          <div className="collection-controls">
            <button
              className="library-trigger"
              title="Library · Open or compare maps (L)"
              aria-label="Browse maps"
              aria-haspopup="dialog"
              aria-keyshortcuts="L"
              disabled={loading}
              onClick={browse}
            >
              <LibraryBig size={16} />
              <span>Library</span>
              <kbd>L</kbd>
            </button>
            {catalog.items.length > 1 && <MapStepper {...nav} />}
          </div>
        </nav>
      )}
      <div className="actions">
        <div className="file-actions" role="group" aria-label="File actions">
          <button
            aria-label="Open map"
            title="Open local files as a new collection (Ctrl+O)"
            className="open-files"
            onClick={openFiles}
          >
            <FolderOpen size={16} />
            <span>Open files</span>
          </button>
          {name && (
            <button
              className="export-button"
              onClick={exportSelection}
              title="Export selection as JSON"
              aria-label="Export selection as JSON"
            >
              <Download size={16} />
              <span>Export JSON</span>
            </button>
          )}
        </div>
        <div
          className="help-actions"
          role="group"
          aria-label="Help and examples"
        >
          {examples && (
            <button
              className="example-button"
              aria-label="Examples"
              title="Recorded examples (E)"
              disabled={loading}
              onClick={examples}
            >
              <BookOpen size={16} />
              <span>Examples</span>
            </button>
          )}
          <button
            className="guide-button"
            title="Map guide and shortcuts (?)"
            aria-label="Map guide and shortcuts"
            onClick={guide}
          >
            <CircleHelp size={18} />
          </button>
        </div>
      </div>
    </header>
  );
}
