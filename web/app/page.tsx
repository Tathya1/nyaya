"use client";

import { useRef, useState } from "react";
import type { Article, AskResult, Passage, ToolCall } from "./types";

const EXAMPLES = [
  "Can the President pardon someone sentenced to death?",
  "What happens when a state law conflicts with a law made by Parliament on a concurrent subject?",
  "Who decides disputes about the election of the Vice-President?",
  "Is there a right to free legal aid?",
];

type Mode = "single" | "agent";

type State =
  | { kind: "idle" }
  | { kind: "loading"; question: string }
  | { kind: "answer"; result: AskResult }
  | { kind: "no-model"; question: string; passages: Passage[] }
  | { kind: "error"; message: string };

async function getJSON<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {}
    throw Object.assign(new Error(detail), { status: res.status });
  }
  return res.json();
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("single");
  const [state, setState] = useState<State>({ kind: "idle" });
  const [focus, setFocus] = useState<string | null>(null);
  const evidenceRef = useRef<HTMLDivElement>(null);

  async function ask(q: string) {
    const text = q.trim();
    if (text.length < 3) return;
    setQuestion(text);
    setFocus(null);
    setState({ kind: "loading", question: text });
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, mode }),
      });
      if (res.status === 503) {
        const passages = await getJSON<Passage[]>(await fetch(`/api/search?k=6&q=${encodeURIComponent(text)}`));
        setState({ kind: "no-model", question: text, passages });
        return;
      }
      setState({ kind: "answer", result: await getJSON<AskResult>(res) });
    } catch (e) {
      setState({ kind: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }

  function showArticle(article: string) {
    setFocus(article);
    const el = evidenceRef.current?.querySelector<HTMLElement>(`[data-article="${CSS.escape(article)}"]`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    el?.focus({ preventScroll: true });
  }

  return (
    <main className="page">
      <header className="masthead">
        <h1>nyaya</h1>
        <p>Questions about the Constitution of India, answered only from its text, with the articles each answer rests on.</p>
      </header>

      <form
        className="ask"
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <label htmlFor="q" className="visually-hidden">Your question</label>
        <textarea
          id="q"
          rows={2}
          value={question}
          placeholder="Ask about rights, offices, procedures…"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              ask(question);
            }
          }}
        />
        <div className="ask-row">
          <fieldset className="mode">
            <legend className="visually-hidden">How to answer</legend>
            <label className={mode === "single" ? "on" : ""}>
              <input type="radio" name="mode" checked={mode === "single"} onChange={() => setMode("single")} />
              Answer from the top passages
            </label>
            <label className={mode === "agent" ? "on" : ""}>
              <input type="radio" name="mode" checked={mode === "agent"} onChange={() => setMode("agent")} />
              Let it look up more articles
            </label>
          </fieldset>
          <button type="submit" disabled={state.kind === "loading" || question.trim().length < 3}>
            {state.kind === "loading" ? "Answering…" : "Ask"}
          </button>
        </div>
      </form>

      {state.kind === "idle" && (
        <section className="examples" aria-label="Example questions">
          <p>Try one of these:</p>
          <ul>
            {EXAMPLES.map((q) => (
              <li key={q}>
                <button type="button" onClick={() => ask(q)}>{q}</button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {state.kind === "error" && (
        <p className="notice error" role="alert">
          The API returned an error: {state.message}. Check that the API server is running (uvicorn nyaya.api:app).
        </p>
      )}

      {state.kind === "loading" && <p className="notice" aria-live="polite">Reading the constitution…</p>}

      {state.kind === "no-model" && (
        <div className="result">
          <section className="answer">
            <p className="notice">
              No language model is configured on the API server, so there is no written answer. Set GROQ_API_KEY
              there to get one. These are the passages it would answer from.
            </p>
          </section>
          <Evidence passages={state.passages} cited={[]} focus={focus} innerRef={evidenceRef} />
        </div>
      )}

      {state.kind === "answer" && (
        <div className="result">
          <AnswerPanel r={state.result} onCite={showArticle} />
          <Evidence passages={state.result.passages} cited={state.result.citations} focus={focus} innerRef={evidenceRef} />
        </div>
      )}

      <footer className="foot">
        Source text: the Constitution of India as published by the Government of India (articles only, no
        schedules; some articles are not at their latest amendment). Answers can be wrong: read the cited text.
      </footer>
    </main>
  );
}

function AnswerPanel({ r, onCite }: { r: AskResult; onCite: (a: string) => void }) {
  const supported = r.citations.filter((c) => !r.unsupported_citations.includes(c));
  const lookups = r.tool_calls.filter((t) => t.tool === "search" || t.tool === "get_article");
  return (
    <section className="answer" aria-live="polite">
      <h2 className="visually-hidden">Answer</h2>
      {r.answerable === false ? (
        <p className="refusal">{r.answer || "The text it was shown does not answer this question."}</p>
      ) : (
        <p className="answer-text">{r.answer}</p>
      )}

      {supported.length > 0 && (
        <div className="cites">
          <span>Rests on</span>
          {supported.map((c) => (
            <button type="button" key={c} className="cite" onClick={() => onCite(c)}>
              {c === "0" ? "Preamble" : `Article ${c}`}
            </button>
          ))}
        </div>
      )}

      {r.unsupported_citations.length > 0 && (
        <p className="unsupported">
          Also cites {r.unsupported_citations.map((c) => `Article ${c}`).join(", ")}, which it was never shown. Treat
          that part of the answer as unverified.
        </p>
      )}

      {lookups.length > 0 && (
        <div className="trace">
          <h3>What it looked up</h3>
          <ol>
            {lookups.map((t, i) => (
              <li key={i}>{describe(t)}</li>
            ))}
          </ol>
        </div>
      )}

      <p className="meta">
        {r.seconds.toFixed(1)} s, {r.steps} model {r.steps === 1 ? "call" : "calls"},{" "}
        {r.prompt_tokens.toLocaleString("en-IN")} prompt tokens
      </p>
    </section>
  );
}

function describe(t: ToolCall): string {
  const a = t.args ?? {};
  if (t.tool === "get_article") return `Read Article ${String(a.number ?? "").replace(/^article\s*/i, "")}`;
  return `Searched for “${String(a.query ?? "")}”`;
}

function Evidence({
  passages,
  cited,
  focus,
  innerRef,
}: {
  passages: Passage[];
  cited: string[];
  focus: string | null;
  innerRef: React.RefObject<HTMLDivElement | null>;
}) {
  const isCited = (p: Passage) => cited.includes(p.article);
  const main = cited.length ? passages.filter(isCited) : passages;
  const rest = cited.length ? passages.filter((p) => !isCited(p)) : [];
  const seen = new Set<string>();
  const anchor = (p: Passage) => {
    const first = !seen.has(p.article);
    seen.add(p.article);
    return first;
  };
  return (
    <section className="evidence" ref={innerRef} aria-label="Text from the constitution">
      <h2>{cited.length ? "The text it relied on" : "Retrieved text"}</h2>
      {main.map((p) => (
        <EvidenceItem key={p.id} p={p} cited={isCited(p)} focused={focus === p.article} anchor={anchor(p)} />
      ))}
      {rest.length > 0 && (
        <>
          <h2 className="rest-head">Also shown to it, not cited</h2>
          {rest.map((p) => (
            <details className="passage folded" key={p.id}>
              <summary>
                <span className="pcite">{p.citation}</span> <span className="ptitle">{p.title}</span>
              </summary>
              <p className="ptext">{p.text}</p>
            </details>
          ))}
        </>
      )}
    </section>
  );
}

function EvidenceItem({ p, cited, focused, anchor }: { p: Passage; cited: boolean; focused: boolean; anchor: boolean }) {
  const [full, setFull] = useState<Article | null>(null);
  const [open, setOpen] = useState(false);

  async function toggle() {
    if (!open && !full) {
      try {
        setFull(await getJSON<Article>(await fetch(`/api/articles/${encodeURIComponent(p.article)}`)));
      } catch {
        setFull(null);
      }
    }
    setOpen(!open);
  }

  const others = full?.passages.filter((q) => q.id !== p.id) ?? [];
  return (
    <article
      className={`passage${cited ? " cited" : ""}${focused ? " focused" : ""}`}
      data-article={anchor ? p.article : undefined}
      tabIndex={anchor ? -1 : undefined}
    >
      <h3>
        <span className="pcite">{p.citation}</span> <span className="ptitle">{p.title}</span>
      </h3>
      <p className="ptext">{p.text}</p>
      {open && others.map((q) => (
        <p className="ptext more" key={q.id}>
          <span className="pcite">{q.citation}</span> {q.text}
        </p>
      ))}
      {p.citation.includes("(") && (
        <button type="button" className="more-btn" onClick={toggle} aria-expanded={open}>
          {open ? "Show less" : "Read the whole article"}
        </button>
      )}
    </article>
  );
}
