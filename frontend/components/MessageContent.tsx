import type { ReactNode } from "react";
import type { Citation } from "@/lib/types";
import CitationBadge from "./CitationBadge";

// Resolves one comma-separated token from inside a bracket to a Citation.
// Observed in production, the token is usually the marker number ("1"), but
// some answers embed a raw loinc_code or setid instead (a backend quirk,
// out of scope here) — falling back to those keeps the marker interactive
// either way instead of rendering dead bracket text.
function resolveToken(token: string, citations: Citation[]): Citation | undefined {
  const trimmed = token.trim();
  const asMarker = Number(trimmed);
  if (Number.isInteger(asMarker)) {
    const byMarker = citations.find((c) => c.marker === asMarker);
    if (byMarker) return byMarker;
  }
  return citations.find((c) => c.loinc_code === trimmed || c.setid === trimmed);
}

// Splits the answer's prose on bracketed citation markers — e.g. "[1]" or
// the multi-citation "[1, 7]" form the backend also emits — and swaps each
// one for an interactive CitationBadge backed by the parallel citations
// array. Brackets that don't resolve to any known citation are left as
// plain text rather than silently dropped.
export default function MessageContent({
  text,
  citations,
}: {
  text: string;
  citations: Citation[];
}) {
  const parts: ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  const bracketRe = /\[([^[\]]+)\]/g;
  while ((match = bracketRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }

    const tokens = match[1].split(",");
    const matched = tokens
      .map((t) => resolveToken(t, citations))
      .filter((c): c is Citation => c !== undefined);

    if (matched.length > 0) {
      parts.push(
        <CitationBadge key={`${match.index}`} label={match[1]} citations={matched} />,
      );
    } else {
      parts.push(match[0]);
    }
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return <p className="whitespace-pre-wrap leading-relaxed">{parts}</p>;
}
