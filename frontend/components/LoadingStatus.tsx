"use client";

import { useEffect, useState } from "react";

// A real query is genuinely slow on Render's free tier, every time — not a
// rare cold-start edge case — and inconsistently so. Live testing during
// development measured requests anywhere from 127s to over 220s (higher
// and more variable than the ~45-51s baseline measured earlier — see
// PHASE5_PLAN.md's Block 5 implementation notes for both sets of numbers).
// These thresholds turn that long, silent wait into a sequence of concrete
// status updates so it reads as "working" rather than "hung", and the
// final stage is deliberately open-ended about how long "still working"
// might mean rather than understating it.
const STAGES: { atSeconds: number; text: string }[] = [
  { atSeconds: 0, text: "Connecting to AskRx..." },
  { atSeconds: 5, text: "Looking up drug information..." },
  { atSeconds: 15, text: "Searching FDA drug labels..." },
  { atSeconds: 30, text: "Cross-referencing ingredients and dosages..." },
  { atSeconds: 50, text: "Reviewing safety information..." },
  { atSeconds: 80, text: "Preparing your answer..." },
  {
    atSeconds: 120,
    text: "Still working — this can take a few minutes, especially right after a period of inactivity.",
  },
];

// Response time varies widely (observed 127-220s+) so the bar is paced to
// that real range and capped short of full width until the response
// actually arrives, rather than pretending to reach 100% on a fixed timer.
const EXPECTED_SECONDS = 180;
const MAX_PROGRESS = 0.94;

function stageForElapsed(seconds: number): string {
  let current = STAGES[0].text;
  for (const stage of STAGES) {
    if (seconds >= stage.atSeconds) current = stage.text;
  }
  return current;
}

export default function LoadingStatus() {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const start = Date.now();
    const interval = setInterval(() => {
      setElapsed(Math.floor((Date.now() - start) / 1000));
    }, 1000);
    return () => clearInterval(interval);
  }, []);

  const progress = Math.min((elapsed / EXPECTED_SECONDS) * MAX_PROGRESS, MAX_PROGRESS);
  const minutes = Math.floor(elapsed / 60);
  const seconds = elapsed % 60;
  const elapsedLabel =
    minutes > 0 ? `${minutes}:${seconds.toString().padStart(2, "0")}` : `${seconds}s`;

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-surface px-4 py-3 max-w-[85%]">
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm text-foreground">{stageForElapsed(elapsed)}</p>
        <span className="text-xs text-muted tabular-nums shrink-0">{elapsedLabel}</span>
      </div>
      <div className="h-1 w-full overflow-hidden rounded-full bg-border">
        <div
          className="h-full rounded-full bg-accent transition-[width] duration-1000 ease-linear"
          style={{ width: `${progress * 100}%` }}
        />
      </div>
    </div>
  );
}
