import type { ChatResponse } from "./types";

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "https://askrx.onrender.com";

// The backend agent chain (RxNorm lookup, HF embedding call, hybrid DB
// retrieval, one or two Gemini round trips) is genuinely slow on Render's
// free tier, and inconsistently so: live requests during development
// measured anywhere from 127s to over 220s, well above the ~45-51s
// baseline the backend team had measured earlier (see PHASE5_PLAN.md's
// Block 5 implementation notes for both sets of numbers). 300s gives real
// headroom above the worst case actually observed without leaving a
// broken request hanging forever.
const REQUEST_TIMEOUT_MS = 300_000;

export async function sendChatMessage(
  message: string,
  threadId: string | null,
): Promise<ChatResponse> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const res = await fetch(`${API_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        ...(threadId ? { thread_id: threadId } : {}),
      }),
      signal: controller.signal,
    });

    if (!res.ok) {
      throw new Error(`Request failed with status ${res.status}`);
    }

    return (await res.json()) as ChatResponse;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(
        "The request timed out. The server may be slow to respond — please try again.",
      );
    }
    throw err;
  } finally {
    clearTimeout(timeout);
  }
}
