"use client";

import { useEffect, useRef, useState } from "react";
import { sendChatMessage } from "@/lib/api";
import { getStoredThreadId, setStoredThreadId } from "@/lib/thread";
import type { ChatMessage } from "@/lib/types";
import MessageContent from "./MessageContent";
import LoadingStatus from "./LoadingStatus";

export default function Chat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const threadIdRef = useRef<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    threadIdRef.current = getStoredThreadId();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const message = input.trim();
    if (!message || loading) return;

    setMessages((prev) => [
      ...prev,
      { id: crypto.randomUUID(), role: "user", content: message },
    ]);
    setInput("");
    setLoading(true);

    try {
      const response = await sendChatMessage(message, threadIdRef.current);
      threadIdRef.current = response.thread_id;
      setStoredThreadId(response.thread_id);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.answer,
          citations: response.citations,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "error",
          content:
            err instanceof Error
              ? err.message
              : "Something went wrong. Please try again.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex h-dvh flex-col">
      <header className="border-b border-border px-4 py-4 sm:px-6">
        <h1 className="text-lg font-medium tracking-tight">AskRx</h1>
        <p className="text-sm text-muted">
          Drug information sourced from FDA DailyMed labels.
        </p>
      </header>

      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto flex max-w-2xl flex-col gap-4">
          {messages.length === 0 && !loading && (
            <div className="rounded-lg border border-border bg-surface px-4 py-4 text-sm text-muted">
              Ask a question about a medication — for example, &ldquo;What are the
              side effects of metformin?&rdquo; Answers can take a few minutes,
              since each query is checked against real FDA drug labels.
            </div>
          )}

          {messages.map((msg) => (
            <div
              key={msg.id}
              className={
                msg.role === "user" ? "flex justify-end" : "flex justify-start"
              }
            >
              {msg.role === "user" && (
                <div className="max-w-[85%] rounded-lg bg-accent px-4 py-2.5 text-sm text-accent-foreground">
                  {msg.content}
                </div>
              )}
              {msg.role === "assistant" && (
                <div className="max-w-[85%] rounded-lg border border-border px-4 py-2.5 text-sm">
                  <MessageContent text={msg.content} citations={msg.citations ?? []} />
                </div>
              )}
              {msg.role === "error" && (
                <div className="max-w-[85%] rounded-lg border border-red-300 bg-red-50 px-4 py-2.5 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
                  {msg.content}
                </div>
              )}
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <LoadingStatus />
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </div>

      <form
        onSubmit={handleSubmit}
        className="border-t border-border px-4 py-4 sm:px-6"
      >
        <div className="mx-auto flex max-w-2xl items-end gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
            placeholder="Ask about a medication..."
            rows={1}
            disabled={loading}
            className="min-h-[42px] flex-1 resize-none rounded-lg border border-border bg-background px-3 py-2.5 text-sm outline-none focus:border-accent disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="shrink-0 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-accent-foreground disabled:opacity-40"
          >
            Send
          </button>
        </div>
      </form>
    </div>
  );
}
