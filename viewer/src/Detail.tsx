import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Copy, Check, Pin, Maximize2 } from "lucide-react";
import {
  type Answer,
  type MapData,
  type Point,
  answerText,
  coord,
  completion,
  firstDifference,
  labelOf,
  number,
} from "./data";
import { id, sameVocabulary } from "./plot";
import { Dialog } from "./Navigation";

import { asText, gradeHint, gradeOf, stopHint } from "./format";

function AnswerGrade({ item }: { item: Answer }) {
  if (!item.verdict) return null;
  const text =
    item.verdict === "error"
      ? "The answer checker reported an error"
      : item.verdict === "timeout"
        ? "The answer checker timed out"
        : gradeHint[gradeOf(item)];
  return (
    <span className={"badge " + item.verdict} title={text} aria-label={text}>
      {item.verdict}
    </span>
  );
}

function textDifference(a: string, b: string) {
  if (a === b) return -1;
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  // Keep the UTF-16 pair intact if two different code points share a high surrogate.
  return i > 0 && /[\uD800-\uDBFF]/.test(a[i - 1]) ? i - 1 : i;
}
function MarkedText({ body, position }: { body: string; position: number }) {
  if (position < 0) return <>{body}</>;
  const end =
    position +
    Array.from(body.slice(position, 36)).slice(0, 14).join("").length;
  return (
    <>
      {body.slice(0, position)}
      <span className="diff">{body.slice(position, end) || "∎"}</span>
      {body.slice(end)}
    </>
  );
}
function CopyText({ value }: { value: string }) {
  const [state, update] = useState("");
  useEffect(() => {
    if (!state) return;
    const timeout = setTimeout(() => update(""), 1800);
    return () => clearTimeout(timeout);
  }, [state]);
  return (
    <button
      className="copy-text"
      title="Copy output"
      aria-label="Copy output"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          update("Copied");
        } catch {
          update("Select text to copy");
        }
      }}
    >
      {state === "Copied" ? <Check size={14} /> : <Copy size={14} />}
      {state && <span role="status">{state}</span>}
    </button>
  );
}
function TokenSequence({ answer, diff }: { answer: Answer; diff: number }) {
  const marker = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = marker.current;
    if (el?.parentElement)
      el.parentElement.scrollTop =
        el.offsetTop - el.parentElement.offsetTop - 45;
  }, [answer, diff]);
  if (diff < 0 || diff >= answer.ids.length) return <>{answer.ids.join(" ")}</>;
  return (
    <>
      {answer.ids.slice(0, diff).join(" ")}{" "}
      <span className="diff" ref={marker}>
        {answer.ids[diff]}
      </span>{" "}
      {answer.ids.slice(diff + 1).join(" ")}
    </>
  );
}
export function Detail({
  map,
  q,
  answer,
  label,
  colors,
  other,
  pinned,
  pin,
  select,
}: {
  map: MapData;
  q: Point;
  answer: Answer | undefined;
  label: number;
  colors: string[];
  other?: MapData;
  pinned?: Point;
  pin: (v: Point | undefined) => void;
  select: (v: Point) => void;
}) {
  const [showTokens, tokens] = useState(false);
  const [big, setBig] = useState(false);
  const [full, showFull] = useState(false);
  const alt = other
    ? other.answers[labelOf(other, q) - 1]
    : pinned
      ? map.answers[labelOf(map, pinned) - 1]
      : undefined;
  const canCompareIds = !other || sameVocabulary(map, other);
  const diff =
    answer && alt && canCompareIds ? firstDifference(answer, alt) : -1;
  const altMap = other ?? map;
  const altPoint = pinned ?? q;
  const columns = useRef<HTMLDivElement>(null);
  const firstText =
    big && answer && alt && !showTokens
      ? textDifference(
          asText(full ? answer.text : answerText(answer, map.metadata)),
          asText(full ? alt.text : answerText(alt, altMap.metadata)),
        )
      : -1;
  function jumpToDiff() {
    columns.current?.querySelectorAll<HTMLPreElement>("pre").forEach((pre) => {
      const marker = pre.querySelector<HTMLElement>(".diff");
      pre.scrollTop = marker
        ? marker.offsetTop - pre.clientHeight / 3
        : pre.scrollHeight;
    });
  }
  const text = showTokens
    ? answer?.ids.join(" ")
    : answer
      ? answerText(answer, map.metadata)
      : "";
  return (
    <div className="details">
      <div className="between">
        <div className="answer-id">
          <span style={{ background: colors[label] }} className="dot" />
          Answer {id(label)}
        </div>
        {answer && <AnswerGrade item={answer} />}
      </div>
      <div key={label} className={"response " + (showTokens ? "mono" : "")}>
        {answer ? (
          showTokens ? (
            <TokenSequence answer={answer} diff={diff} />
          ) : (
            asText(answerText(answer, map.metadata))
          )
        ) : (
          "The selected region has not been computed."
        )}
      </div>
      {answer && map.metadata.thinking && (
        <div className="thought-status">
          Thinking · {completion(answer, map.metadata).state}
        </div>
      )}
      {!answer && pinned && (
        <button className="text-button" onClick={() => pin(undefined)}>
          Unpin answer
        </button>
      )}
      {answer && (
        <div className="between tiny">
          <span title={stopHint[answer.stop]}>
            {answer.ids.length.toLocaleString("en")} tokens <i />{" "}
            {answer.stop === "eog" ? "EOG" : "Limit"}
          </span>
          <div className="flex">
            {(answer.ids.length > 32 || answer.text.length > 64 || alt) && (
              <button
                title="Expand response"
                aria-label="Expand response"
                onClick={() => setBig(true)}
              >
                <Maximize2 size={14} />
              </button>
            )}
            {!other && (
              <button
                title={pinned ? "Unpin answer" : "Pin answer for comparison"}
                aria-pressed={!!pinned}
                onClick={() => pin(pinned ? undefined : q)}
              >
                <Pin size={14} />
              </button>
            )}
            <button
              onClick={() => tokens(!showTokens)}
              aria-pressed={showTokens}
            >
              {showTokens ? "Text" : "Token IDs"}
            </button>
            <CopyText value={text ?? ""} />
          </div>
        </div>
      )}
      {(other || pinned) && (
        <div className="versus">
          {other ? (
            <div className="between">
              <strong>
                {other.name} · {other.metadata.mode}
              </strong>
              {alt && <AnswerGrade item={alt} />}
            </div>
          ) : (
            pinned && (
              <div className="between">
                <button className="jump" onClick={() => select(pinned)}>
                  Pinned {id(labelOf(map, pinned))} ·{" "}
                  {coord(map, pinned).map(number).join(" / ")}
                  <ArrowUpRight size={13} />
                </button>
                {alt && <AnswerGrade item={alt} />}
              </div>
            )
          )}
          <div
            key={other?.name + "/" + String(pinned ?? q)}
            className="response"
          >
            {alt ? (
              showTokens ? (
                <TokenSequence answer={alt} diff={diff} />
              ) : (
                asText(answerText(alt, (other || map).metadata))
              )
            ) : (
              "Unknown"
            )}
          </div>
          {alt && answer && (
            <div className="tiny">
              {!canCompareIds
                ? "Token vocabularies not verified"
                : diff < 0
                  ? "Identical token sequence"
                  : "First difference at token " + diff + " (zero-based)"}
            </div>
          )}
        </div>
      )}
      {answer && big && (
        <Dialog
          title="Expanded response"
          closeLabel="Close response"
          close={() => {
            setBig(false);
            showFull(false);
          }}
          className={"reader" + (alt ? " split" : "")}
        >
          <div className="reader-bar">
            <div className="segmented">
              <button
                aria-pressed={!showTokens && !full}
                onClick={() => {
                  tokens(false);
                  showFull(false);
                }}
              >
                Final text
              </button>
              {(map.metadata.thinking ||
                altMap.metadata.thinking ||
                answer.stop === "limit" ||
                alt?.stop === "limit") && (
                <button
                  aria-pressed={!showTokens && full}
                  onClick={() => {
                    tokens(false);
                    showFull(true);
                  }}
                >
                  Full output
                </button>
              )}
              <button aria-pressed={showTokens} onClick={() => tokens(true)}>
                Token IDs
              </button>
            </div>
            {alt && (showTokens ? diff >= 0 : firstText >= 0) && (
              <button className="reader-difference" onClick={jumpToDiff}>
                Jump to first {showTokens ? "token" : "text"} difference
              </button>
            )}
            {alt && canCompareIds && (
              <span>
                {diff < 0
                  ? "Identical token sequence"
                  : "First difference at token " + diff + " (zero-based)"}
              </span>
            )}
          </div>
          <div className="reader-content" ref={columns}>
            {[
              { data: map, point: q, item: answer },
              ...(alt ? [{ data: altMap, point: altPoint, item: alt }] : []),
            ].map(({ data, point, item }, i) => {
              const body = full ? item.text : answerText(item, data.metadata);
              return (
                <article key={i}>
                  <div className="reader-info">
                    <div className="between">
                      <strong title={data.name}>
                        {i && pinned ? "Pinned" : data.name} ·{" "}
                        {id(labelOf(data, point))}
                      </strong>
                      <CopyText
                        value={showTokens ? item.ids.join(" ") : body}
                      />
                    </div>
                    <div className="reader-facts">
                      <AnswerGrade item={item} />
                      {item.ids.length.toLocaleString("en")} tokens ·{" "}
                      <span title={stopHint[item.stop]}>
                        {item.stop === "limit" ? "Token limit" : "End token"}
                      </span>
                    </div>
                    <div className="reader-coords">
                      {coord(data, point).map(number).join(" / ")}
                    </div>
                  </div>
                  <pre key={String(showTokens) + String(full)} tabIndex={0}>
                    {showTokens ? (
                      <TokenSequence answer={item} diff={diff} />
                    ) : (
                      <MarkedText body={asText(body)} position={firstText} />
                    )}
                  </pre>
                </article>
              );
            })}
          </div>
        </Dialog>
      )}
    </div>
  );
}
