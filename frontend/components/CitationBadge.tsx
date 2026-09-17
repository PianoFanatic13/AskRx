"use client";

import { useEffect, useRef, useState } from "react";
import type { Citation } from "@/lib/types";

// Renders one bracketed marker (e.g. "[1]" or the multi-citation "[1, 7]"
// form the backend also emits) as an interactive element backed by its
// resolved Citation(s). Click-to-toggle (not hover-only) so it also works
// on touch devices, with an outside-click listener to close it again.
export default function CitationBadge({
  label,
  citations,
}: {
  label: string;
  citations: Citation[];
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    function handleClick(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, [open]);

  return (
    <span ref={ref} className="relative inline-block">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="mx-0.5 rounded px-1 align-super text-[0.7em] font-medium text-accent hover:bg-accent/10 focus:outline-none focus:ring-1 focus:ring-accent"
      >
        [{label}]
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-10 mb-2 w-64 -translate-x-1/2 rounded-lg border border-border bg-background p-3 text-left text-xs normal-case shadow-sm"
        >
          {citations.map((citation, i) => (
            <span
              key={`${citation.setid}-${citation.marker}`}
              className={i > 0 ? "mt-2 block border-t border-border pt-2" : "block"}
            >
              <span className="block font-medium text-foreground">
                {citation.section_title_path}
              </span>
              <span className="mt-1 block text-muted">Set ID: {citation.setid}</span>
              {citation.loinc_code && (
                <span className="mt-0.5 block text-muted">
                  LOINC: {citation.loinc_code}
                </span>
              )}
            </span>
          ))}
        </span>
      )}
    </span>
  );
}
