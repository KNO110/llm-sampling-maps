import { useEffect, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import { type Point } from "./data";
import { samePoint } from "./plot";

export function Splitter() {
  const [size, setSize] = useState<number>();
  const [max, setMax] = useState(700);
  const [now, setNow] = useState(320);
  const grip = useRef<HTMLDivElement>(null);
  const start = useRef<{ x: number; w: number } | null>(null);
  useEffect(() => {
    const root = grip.current!.closest<HTMLElement>(".workspace")!;
    const sidebar = root.querySelector<HTMLElement>(".right")!;
    const left = root.querySelector<HTMLElement>(".left")!;
    const measure = () => {
      if (!root.clientWidth || !left.clientWidth || !sidebar.clientWidth)
        return;
      const limit = Math.max(
        267,
        Math.min(780, root.clientWidth - left.offsetWidth - 446),
      );
      setMax(limit);
      setNow(sidebar.offsetWidth);
    };
    const observer = new ResizeObserver(measure);
    observer.observe(root);
    observer.observe(sidebar);
    measure();
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const root = grip.current!.closest<HTMLElement>(".workspace")!;
    if (size)
      root.style.setProperty("--inspector-width", Math.min(size, max) + "px");
    else root.style.removeProperty("--inspector-width");
    return () => {
      root.style.removeProperty("--inspector-width");
    };
  }, [size, max]);
  function resize(w: number) {
    setSize(Math.max(267, Math.min(max, w)));
  }
  return (
    <div
      ref={grip}
      role="separator"
      aria-label="Inspector width"
      aria-orientation="vertical"
      aria-valuemin={267}
      aria-valuemax={max}
      aria-valuenow={now}
      tabIndex={0}
      className="splitter"
      title="Drag to resize the inspector · Double-click to reset"
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        start.current = { x: e.clientX, w: now };
      }}
      onPointerMove={(e) => {
        if (start.current)
          resize(start.current.w + start.current.x - e.clientX);
      }}
      onLostPointerCapture={() => {
        start.current = null;
      }}
      onDoubleClick={() => setSize(undefined)}
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          resize(now + (e.key === "ArrowLeft" ? 24 : -24));
        } else if (e.key === "Enter") setSize(undefined);
      }}
    />
  );
}

type Position = { past: Point[]; current: Point; future: Point[] };
const initial = (current: Point): Position => ({
  past: [],
  current,
  future: [],
});

export function useSelection() {
  const [position, set] = useState(initial([0, 0, 0]));
  const dragging = useRef(false);
  const started = useRef(false);
  const { past, current, future } = position;
  function select(point: Point) {
    const continuing = dragging.current && started.current;
    if (dragging.current && !samePoint(point, current)) started.current = true;
    set((p) =>
      samePoint(p.current, point)
        ? p
        : {
            past: continuing ? p.past : [...p.past.slice(-79), p.current],
            current: point,
            future: [],
          },
    );
  }
  function travel(forward: boolean) {
    const list = forward ? future : past;
    const target = list.at(-1);
    if (!target) return;
    set(
      forward
        ? {
            past: [...past, current],
            current: target,
            future: future.slice(0, -1),
          }
        : {
            past: past.slice(0, -1),
            current: target,
            future: [...future, current],
          },
    );
    return target;
  }
  function drag(value: boolean) {
    dragging.current = value;
    started.current = false;
  }
  return {
    q: current,
    select,
    travel,
    drag,
    canBack: !!past.length,
    canNext: !!future.length,
    start: (point: Point) => {
      drag(false);
      set(initial(point));
    },
  };
}

export function Dialog({
  title,
  close,
  className = "",
  closeLabel = "Close dialog",
  children,
}: {
  title: string;
  close: () => void;
  className?: string;
  closeLabel?: string;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      className={"dialog-shell " + className}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        close();
      }}
      onClick={(event) => {
        if (event.target === dialog.current) close();
      }}
    >
      <section>
        <div className="between dialog-heading">
          <h3>{title}</h3>
          <button
            className="icon"
            aria-label={closeLabel}
            autoFocus
            onClick={close}
          >
            <X size={18} />
          </button>
        </div>
        {children}
      </section>
    </dialog>
  );
}

export function Guide({
  multiple,
  examples,
  close,
}: {
  multiple: boolean;
  examples: boolean;
  close: () => void;
}) {
  return (
    <Dialog title="Map guide" close={close} className="map-guide">
      <div className="guide-grid">
        <div>
          <h4>Read a region</h4>
          <p>
            Each region produces one token sequence for this model, prompt and
            seed. Select a point to see its answer. Use 2D for a cross section
            or 1D to see even a single float value.
          </p>
          <h4>Find a change</h4>
          <p>
            In the inspector, select a distance to jump to the nearest change.
            Use the magnifier to compare the original point and its neighbor. A
            distance of 5% means the largest parameter movement is 5% of its
            recorded range. A ≤ sign marks an upper bound.
          </p>
          <h4>Interpret a percentage</h4>
          <p>
            Share measures how much of the map gives each answer. Each grid
            point has equal weight. On continuous ranges, wider intervals count
            more. Shares apply to this prompt and seed.
          </p>
          <h4>Read the labels</h4>
          <p>
            <strong>Complete</strong> means every setting has a recorded output.
            Unknown regions still need computation. <strong>EOG</strong> means
            the model emitted an end token. Limit means it reached the token
            cap.
          </p>
          <p>
            <strong>Pass / Fail</strong> grades the model’s answer against the
            recorded checker. Unrated means there is no verdict.
          </p>
        </div>
        <div>
          <h4>Keyboard shortcuts</h4>
          <dl>
            {[
              ...(multiple
                ? [
                    ["Previous / next map", "[", "]"],
                    ["Jump to map number", "G"],
                  ]
                : []),
              ["Open library", "L"],
              ...(examples ? [["Recorded examples", "E"]] : []),
              ["Open files", "Ctrl O"],
              ["Search answers", "/"],
              ["Back / forward", "Alt ←", "Alt →"],
              ["Change dimension", "1", "2", "3"],
              ["Answers / correctness", "A", "V"],
              ["Pin answer", "P"],
              ["Focus map", "F"],
              ["Step in a value field", "↑", "↓"],
              ["Show this guide", "?"],
              ["Close panel", "Esc"],
            ].map(([label, ...keys]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>
                  {keys.map((key) => (
                    <kbd key={key}>{key}</kbd>
                  ))}
                </dd>
              </div>
            ))}
          </dl>
          <h4>Compare two maps</h4>
          <p>
            In Library, {multiple ? "" : "add another file, then "}choose
            Compare two. Set A, then choose a compatible B. Use Ctrl+Enter to
            apply. Pin an answer to compare two points on one map.
            {multiple &&
              " Click the map number to jump within the filtered list."}
          </p>
        </div>
      </div>
    </Dialog>
  );
}
