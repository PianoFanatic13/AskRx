// The full message list is never persisted (there's no GET /history on the
// backend) — only the thread_id survives a reload, so a returning visitor's
// next message still lands in the same server-side conversation.
const THREAD_ID_KEY = "askrx_thread_id";

export function getStoredThreadId(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(THREAD_ID_KEY);
  } catch {
    return null;
  }
}

export function setStoredThreadId(threadId: string): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(THREAD_ID_KEY, threadId);
  } catch {
    // localStorage can be unavailable (private browsing, blocked storage) —
    // the app still works, it just won't remember the thread on reload.
  }
}
