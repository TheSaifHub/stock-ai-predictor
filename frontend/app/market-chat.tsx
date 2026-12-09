"use client";

import { FormEvent, useState } from "react";

type Source = { url: string; publisher: string; title: string };

type Turn = { role: "user" | "assistant"; content: string; sources?: Source[]; tools?: string[] };

export function MarketChat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const prompt = question.trim();
    if (!prompt || pending) return;
    setPending(true);
    setError("");
    try {
      const base = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
      const response = await fetch(new URL("/api/chat", base), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: prompt,
          history: turns.slice(-6).map(({ role, content }) => ({ role, content: content.slice(0, 4000) })),
        }),
        signal: AbortSignal.timeout(120000),
      });
      if (response.status === 429) {
        const minutes = Math.max(1, Math.ceil(Number(response.headers.get("Retry-After") || 3600) / 60));
        throw new Error(`Hourly question limit reached. Try again in ${minutes} min.`);
      }
      if (!response.ok) throw new Error("The assistant is unavailable. Please try again later.");
      const { answer, sources, tools_used } = await response.json() as { answer: string; sources: Source[]; tools_used: string[] };
      setTurns([...turns, { role: "user", content: prompt }, { role: "assistant", content: answer, sources, tools: tools_used }]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to reach the assistant.");
    } finally {
      setPending(false);
    }
  }

  return <section className="panel market-chat" aria-labelledby="market-chat-title">
    <h2 id="market-chat-title">Ask the market assistant</h2>
    <p className="meta">Educational analysis · Not investment advice</p>
    <div role="log" aria-label="Market conversation">
      {turns.map((turn, index) => <div key={index} className="chat-turn">
        <strong>{turn.role === "user" ? "You" : "Market assistant"}</strong>
        <p>{turn.content}</p>
        {!!turn.sources?.length && <ol aria-label="Sources">{turn.sources.map(({ url, publisher, title }) =>
          <li key={url}><a href={url} target="_blank" rel="noopener noreferrer">{publisher} &middot; {title}</a></li>
        )}</ol>}
        {turn.role === "assistant" && <small>Used: {turn.tools?.join(" · ") || "no tools"}</small>}
      </div>)}
    </div>
    <form onSubmit={send}>
      <label htmlFor="market-question">Your market question</label>
      <textarea id="market-question" value={question} onChange={e => setQuestion(e.target.value)}
        placeholder="How accurate has the SENSEX model been?" maxLength={500} rows={2} disabled={pending} required />
      <button disabled={pending || !question.trim()} type="submit">{pending ? "Checking sources…" : "Ask question"}</button>
    </form>
    {error && <p role="alert">{error}</p>}
  </section>;
}
