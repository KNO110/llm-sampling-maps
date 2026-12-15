import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, ScanLine } from "lucide-react";
import {
  type MapData,
  type Point,
  names,
  len,
  number,
  seek,
  raw,
  indexAt,
  at,
  ratio,
} from "./data";
import { format } from "./format";
export function Slider({
  map,
  q,
  i,
  ordinal,
  set,
  clip,
  toggle,
  disabled,
  drag,
}: {
  map: MapData;
  q: Point;
  i: number;
  ordinal: boolean;
  set: (n: number) => void;
  clip: boolean;
  toggle: () => void;
  disabled: boolean;
  drag: (active: boolean) => void;
}) {
  const axis = map.axes[i];
  const [text, setText] = useState(number(at(axis, q[i])));
  const [invalid, error] = useState(false);
  useEffect(() => {
    setText(number(at(axis, q[i])));
    error(false);
  }, [q, i, axis]);
  const parsed = Number(text.trim().replace(",", "."));
  function apply() {
    const n = seek(axis, parsed);
    if (!text.trim() || n < 0) {
      error(true);
      return;
    }
    error(false);
    setText(number(at(axis, n)));
    set(n);
  }
  const closest = seek(axis, parsed, true);
  const step = (direction: number) => {
    const next = Math.min(len(axis) - 1, Math.max(0, q[i] + direction));
    error(false);
    setText(number(at(axis, next)));
    set(next);
  };
  return (
    <div className="coordinate">
      <div className="between">
        <label htmlFor={"input" + i}>
          <span className={"axis-mark c" + i} />
          {names[i]}
        </label>
        <div className="step-field">
          <input
            id={"input" + i}
            aria-invalid={invalid}
            value={text}
            inputMode="decimal"
            title={
              "Binary32 · 0x" +
              raw(axis, q[i]).toString(16).padStart(8, "0") +
              " · ↑/↓ Step one value"
            }
            onChange={(e) => {
              setText(e.target.value);
              error(false);
            }}
            onBlur={apply}
            onKeyDown={(e) => {
              if (e.key === "ArrowUp" || e.key === "ArrowDown") {
                e.preventDefault();
                step(e.key === "ArrowUp" ? 1 : -1);
              }
              if (e.key === "Enter") e.currentTarget.blur();
              if (e.key === "Escape") {
                error(false);
                setText(number(at(axis, q[i])));
              }
            }}
          />
          <div className="step-pair">
            {[1, -1].map((delta) => (
              <button
                type="button"
                key={delta}
                aria-label={(delta > 0 ? "Increase " : "Decrease ") + names[i]}
                title={(delta > 0 ? "Next" : "Previous") + " recorded value"}
                disabled={q[i] + delta < 0 || q[i] + delta >= len(axis)}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => step(delta)}
              >
                {delta > 0 ? (
                  <ChevronUp size={12} />
                ) : (
                  <ChevronDown size={12} />
                )}
              </button>
            ))}
          </div>
        </div>
      </div>
      {invalid && (
        <div className="problem" role="status">
          <span>Outside the recorded values</span>
          {closest >= 0 && text.trim() && (
            <button
              className="text-button"
              onClick={() => {
                set(closest);
                setText(number(at(axis, closest)));
                error(false);
              }}
            >
              Use {number(at(axis, closest))}
            </button>
          )}
        </div>
      )}
      <input
        type="range"
        aria-label={names[i] + " slider"}
        min={0}
        max={axis.grid && ordinal ? len(axis) - 1 : 10000}
        step={1}
        value={
          axis.grid && ordinal
            ? q[i]
            : Math.round(10000 * ratio(axis, q[i], ordinal))
        }
        aria-valuetext={number(at(axis, q[i]))}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag(true);
        }}
        onLostPointerCapture={() => drag(false)}
        onKeyDown={(e) => {
          if (
            ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"].includes(e.key)
          ) {
            e.preventDefault();
            step(e.key === "ArrowUp" || e.key === "ArrowRight" ? 1 : -1);
          }
        }}
        style={
          {
            "--fill": `${ratio(axis, q[i], ordinal) * 100}%`,
          } as React.CSSProperties
        }
        disabled={len(axis) === 1}
        onChange={(e) =>
          set(
            axis.grid && ordinal
              ? +e.target.value
              : indexAt(axis, +e.target.value / 10000, ordinal),
          )
        }
      />
      <div className="between ends">
        <span>{number(at(axis, 0))}</span>
        {!disabled ? (
          <button
            disabled={disabled}
            onClick={toggle}
            aria-pressed={clip}
            title={"Clip the 3D volume at this " + names[i] + " value"}
          >
            <ScanLine size={12} />
            {clip ? "Clipped" : "Clip"}
          </button>
        ) : axis.grid ? (
          <span>{format(len(axis))} values</span>
        ) : null}
        <span>{number(at(axis, len(axis) - 1))}</span>
      </div>
    </div>
  );
}
