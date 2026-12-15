import { useEffect, useLayoutEffect, useRef } from "react";
import {
  type Point,
  at,
  edge,
  indexAt,
  len,
  names,
  number,
  ratio,
  tick,
} from "./data";
import { type Plot, type Piece, pointTip } from "./plot";
import type { Boundary } from "./Boundary";

export function Slice({
  plot,
  boxes,
  fixed,
  boundary,
  onSelect,
}: {
  plot: Plot;
  boxes: Piece[];
  fixed: number;
  boundary?: Boundary;
  onSelect: (p: Point) => void;
}) {
  const element = useRef<HTMLCanvasElement>(null);
  const tooltip = useRef<HTMLDivElement>(null);
  const select = useRef(onSelect);
  useLayoutEffect(() => {
    select.current = onSelect;
  }, [onSelect]);
  useEffect(() => {
    const canvas = element.current!;
    const tip = tooltip.current!;
    tip.hidden = true;
    const ctx = canvas.getContext("2d")!;
    const { q, map, ordinal } = plot;
    const [x, y] = [0, 1, 2].filter((i) => i !== fixed);
    const axes = boundary?.axes || map.axes;
    const start = boundary?.start || [0, 0, 0];
    const a = axes[x],
      b = axes[y];
    const ox = boundary ? 106 : 82,
      oy = 28;
    const relative = (p: Point, i: number) =>
      ratio(axes[i], p[i] - start[i], ordinal);
    const cut = (r: Piece, i: number, high: boolean) => {
      if (!boundary) return (high ? r.high : r.low)[i];
      const pos = (high ? r.ordinalHigh! : r.ordinalLow!)[i] - start[i];
      return edge(axes[i], Math.max(0, Math.min(len(axes[i]), pos)), ordinal);
    };
    let w = 0,
      h = 0;
    const draw = () => {
      const W = canvas.clientWidth,
        H = canvas.clientHeight,
        scale = Math.min(2, window.devicePixelRatio);
      canvas.width = W * scale;
      canvas.height = H * scale;
      ctx.scale(scale, scale);
      w = Math.max(1, W - ox - 36);
      h = Math.max(1, H - oy - 76);
      for (const r of boxes) {
        if (!(
          r.ordinalLow![fixed] <= q[fixed] && q[fixed] < r.ordinalHigh![fixed]
        ))
          continue;
        const x0 = cut(r, x, false),
          x1 = cut(r, x, true),
          y0 = cut(r, y, false),
          y1 = cut(r, y, true);
        const l = ox + w * x0,
          t = oy + h * (1 - y1),
          width = w * (x1 - x0),
          height = h * (y1 - y0);
        if (width <= 0 || height <= 0) continue;
        ctx.fillStyle = r.color;
        ctx.fillRect(l, t, width + 0.25, height + 0.25);
        if (width > 4 && height > 4) {
          ctx.strokeStyle = "rgba(13,40,65,.2)";
          ctx.strokeRect(l, t, width, height);
        }
      }
      ctx.fillStyle = "#526277";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "11px 'IBM Plex Mono',monospace";
      const n = W < 480 ? 2 : 5;
      for (let j = 0; j <= n; j++) {
        const f = j / n;
        ctx.fillText(tick(a, indexAt(a, f, ordinal)), ox + f * w, oy + h + 20);
        ctx.textAlign = "right";
        ctx.fillText(
          tick(b, indexAt(b, f, ordinal)),
          ox - 10,
          oy + (1 - f) * h,
        );
        ctx.textAlign = "center";
      }
      ctx.font = "bold 13px Manrope,sans-serif";
      ctx.fillText(names[x], ox + w / 2, H - 20);
      ctx.save();
      ctx.translate(14, oy + h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(names[y], 0, 0);
      ctx.restore();
      const px = ox + relative(q, x) * w,
        py = oy + (1 - relative(q, y)) * h;
      if (boundary) {
        const { ref, alt } = boundary;
        const marks = [ref, alt].map((p, j) => ({
          x: ox + relative(p, x) * w,
          y: oy + (1 - relative(p, y)) * h,
          name: j ? "B" : "A",
          visible: p[fixed] === q[fixed],
        }));
        ctx.save();
        ctx.setLineDash([5, 4]);
        if (marks.every((m) => m.visible)) {
          ctx.beginPath();
          ctx.moveTo(marks[0].x, marks[0].y);
          ctx.lineTo(marks[1].x, marks[1].y);
          ctx.strokeStyle = "#173755";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        ctx.setLineDash([]);
        for (const m of marks) {
          if (!m.visible) continue;
          const dx = m.x > ox + w - 30 ? -18 : 18;
          const dy = m.y < oy + 24 ? 20 : -20;
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = "#193451";
          ctx.beginPath();
          ctx.moveTo(m.x, m.y);
          ctx.lineTo(m.x + dx, m.y + dy);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(m.x, m.y, 4.5, 0, 2 * Math.PI);
          ctx.fillStyle = "white";
          ctx.fill();
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(m.x + dx, m.y + dy, 10, 0, 2 * Math.PI);
          ctx.fillStyle = "#193451";
          ctx.fill();
          ctx.strokeStyle = "#fff";
          ctx.stroke();
          ctx.fillStyle = "#fff";
          ctx.font = "bold 12px Manrope,sans-serif";
          ctx.fillText(m.name, m.x + dx, m.y + dy);
        }
        ctx.restore();
      }
      ctx.strokeStyle = "#fff";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(px, oy);
      ctx.lineTo(px, oy + h);
      ctx.moveTo(ox, py);
      ctx.lineTo(ox + w, py);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "white";
      ctx.fillStyle = "#172834";
      ctx.fill();
      ctx.stroke();
    };
    const hide = () => {
      tip.hidden = true;
    };
    const pick = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const nx = (e.clientX - rect.left - ox) / w,
        ny = 1 - (e.clientY - rect.top - oy) / h;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return hide();
      const next = [...q] as Point;
      next[x] = start[x] + indexAt(a, nx, ordinal);
      next[y] = start[y] + indexAt(b, ny, ordinal);
      if (e.type === "pointerdown") {
        if (e.button === 0) select.current(next);
        return hide();
      }
      tip.textContent = pointTip(plot, next);
      tip.hidden = false;
      tip.style.left =
        Math.max(
          8,
          Math.min(
            e.clientX - rect.left + 14,
            rect.width - tip.offsetWidth - 8,
          ),
        ) + "px";
      tip.style.top =
        Math.max(
          canvas.offsetTop,
          canvas.offsetTop + e.clientY - rect.top - tip.offsetHeight - 10,
        ) + "px";
    };
    canvas.addEventListener("pointerdown", pick);
    canvas.addEventListener("pointermove", pick);
    canvas.addEventListener("pointerleave", hide);
    const ob = new ResizeObserver(draw);
    ob.observe(canvas);
    draw();
    return () => {
      ob.disconnect();
      canvas.removeEventListener("pointerdown", pick);
      canvas.removeEventListener("pointermove", pick);
      canvas.removeEventListener("pointerleave", hide);
    };
  }, [plot, boxes, fixed, boundary]);
  return (
    <>
      <canvas
        aria-label={`Two-dimensional slice at ${names[fixed]} = ${number(at(plot.map.axes[fixed], plot.q[fixed]))}`}
        ref={element}
        className="slice"
      />
      <div hidden ref={tooltip} className="hover-tip" aria-hidden="true" />
    </>
  );
}
