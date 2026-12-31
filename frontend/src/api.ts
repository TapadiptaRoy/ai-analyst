// Talks to the FastAPI backend.

export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export interface Timings {
  link_ms: number;
  llm_ms: number;
  db_ms: number;
  total_ms: number;
}

export interface AskResponse {
  question: string;
  answer: string;
  sql: string | null;
  columns: string[];
  rows: unknown[][];
  row_count: number;
  truncated: boolean;
  chart: { data: object[]; layout: object } | null;
  attempts: number;
  error: string | null;
  error_stage: string | null;
  linked_tables: string[];
  timings: Timings;
  input_tokens: number;
  output_tokens: number;
}

export interface StepEvent {
  step: string;
  detail: string;
}

interface StreamHandlers {
  onStep: (step: StepEvent) => void;
  onResult: (result: AskResponse) => void;
  onError: (message: string) => void;
}

/** Ask a question and receive live progress (Server-Sent Events). Returns a function that cancels. */
export function streamAsk(question: string, handlers: StreamHandlers): () => void {
  const url = `${API_URL}/ask/stream?question=${encodeURIComponent(question)}`;
  const source = new EventSource(url);
  let finished = false;

  source.addEventListener("step", (e) => {
    handlers.onStep(JSON.parse((e as MessageEvent).data) as StepEvent);
  });

  source.addEventListener("result", (e) => {
    finished = true;
    source.close();
    handlers.onResult(JSON.parse((e as MessageEvent).data) as AskResponse);
  });

  source.addEventListener("error", (e) => {
    if (finished) return;
    finished = true;
    source.close();
    const data = (e as MessageEvent).data;
    if (data) {
      handlers.onError((JSON.parse(data) as { message: string }).message);
    } else {
      // Browsers hide the HTTP status here: usually the server is down or the rate limit was reached.
      handlers.onError("Couldn't reach the server, or too many questions in a short time. Please wait a moment and try again.");
    }
  });

  return () => {
    finished = true;
    source.close();
  };
}
