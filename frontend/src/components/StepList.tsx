import type { StepEvent } from "../api";

const LABELS: Record<string, string> = {
  link: "Finding relevant tables",
  generate: "Writing SQL",
  guard: "Safety check",
  execute: "Running the query",
  check: "Checking the result",
  answer: "Writing the answer",
};

interface Props {
  steps: StepEvent[];
  running: boolean;
}

export default function StepList({ steps, running }: Props) {
  if (steps.length === 0 && !running) return null;
  return (
    <ol className="steps">
      {steps.map((s, i) => (
        <li key={i} className={s.detail.includes("error") || s.detail.includes("rejected") ? "step warn" : "step done"}>
          <span className="step-label">{LABELS[s.step] ?? s.step}</span>
          <span className="step-detail">{s.detail}</span>
        </li>
      ))}
      {running && (
        <li className="step pending">
          <span className="spinner" aria-hidden="true" />
          <span className="step-label">Working…</span>
        </li>
      )}
    </ol>
  );
}
