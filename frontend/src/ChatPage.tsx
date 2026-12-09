import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from "react";
import {
  ApiError,
  ASK_FAILED,
  askStream,
  SessionExpiredError,
  type AnswerResponse,
  type Citation,
  type WarningKey,
} from "./api";
import type { Session } from "./session";

const PdfViewer = lazy(() => import("./PdfViewer").then((module) => ({ default: module.PdfViewer })));

export const WARNING_LABELS: Record<WarningKey, string> = {
  scan_warning: "Scanned page: check the PDF",
  attendance_not_checked: "Attendance not checked",
};

interface ChatTurn {
  id: number;
  question: string;
  text: string;
  reply: AnswerResponse | null;
  error: string | null;
  streaming: boolean;
}

interface ChatPageProps {
  session: Session;
  onSessionExpired: () => void;
}

function citationLabel(citation: Citation): string {
  return `${citation.file_name ?? citation.doc_id}, p. ${citation.page}`;
}

function uniqueCitations(citations: Citation[]): Citation[] {
  const seen = new Set<string>();
  return citations.filter((citation) => {
    const key = citationLabel(citation);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function AnswerBubble({
  turn,
  onOpen,
}: {
  turn: ChatTurn;
  onOpen: (citation: Citation) => void;
}) {
  const waiting = turn.streaming && !turn.text;
  return (
    <div className="bubble assistant" aria-busy={turn.streaming}>
      {waiting && <span className="thinking">Thinking…</span>}
      {turn.text && <p className="answer-text">{turn.text}</p>}
      {turn.streaming && <span className="stream-cursor" aria-hidden="true" />}
      {turn.error && (
        <p className="form-error" role="alert">
          {turn.error}
        </p>
      )}
      {turn.reply && turn.reply.warnings.length > 0 && (
        <ul className="badges">
          {turn.reply.warnings.map((key) => (
            <li key={key} className="warning-badge">
              {WARNING_LABELS[key]}
            </li>
          ))}
        </ul>
      )}
      {turn.reply && turn.reply.citations.length > 0 && (
        <ul className="citations" aria-label="Sources">
          {uniqueCitations(turn.reply.citations).map((citation) => (
            <li key={citation.chunk_id}>
              <button
                type="button"
                className="citation-chip"
                onClick={() => onOpen(citation)}
              >
                {citationLabel(citation)}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function ChatPage({ session, onSessionExpired }: ChatPageProps) {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [question, setQuestion] = useState("");
  const nextId = useRef(0);
  const pending = useRef<AbortController | null>(null);
  const [opened, setOpened] = useState<Citation | null>(null);
  const busy = turns.some((turn) => turn.streaming);

  useEffect(() => () => pending.current?.abort(), []);

  function updateTurn(id: number, change: (turn: ChatTurn) => Partial<ChatTurn>): void {
    setTurns((current) =>
      current.map((turn) => (turn.id === id ? { ...turn, ...change(turn) } : turn)),
    );
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const asked = question.trim();
    if (!asked || busy) return;
    const id = nextId.current++;
    const turn: ChatTurn = { id, question: asked, text: "", reply: null, error: null, streaming: true };
    setTurns((current) => [...current, turn]);
    setQuestion("");
    const controller = new AbortController();
    pending.current = controller;
    try {
      const reply = await askStream(session.token, asked, {
        onDelta: (delta) => updateTurn(id, (current) => ({ text: current.text + delta })),
        onReset: () => updateTurn(id, () => ({ text: "" })),
      }, controller.signal);
      updateTurn(id, () => ({ text: reply.answer, reply, streaming: false }));
    } catch (caught) {
      if (controller.signal.aborted) return;
      if (caught instanceof SessionExpiredError) {
        onSessionExpired();
        return;
      }
      const message = caught instanceof ApiError ? caught.message : ASK_FAILED;
      updateTurn(id, () => ({ text: "", error: message, streaming: false }));
    }
  }

  return (
    <section className="chat">
      <ol className="chat-log" aria-live="polite">
        {turns.map((turn) => (
          <li key={turn.id} className="chat-turn">
            <p className="bubble user">{turn.question}</p>
            <AnswerBubble
              turn={turn}
              onOpen={setOpened}
            />
          </li>
        ))}
      </ol>
      <form className="chat-form" onSubmit={handleSubmit}>
        <label htmlFor="question" className="visually-hidden">
          Question
        </label>
        <input
          id="question"
          value={question}
          placeholder="Ask about rules, syllabus, calendar or your marks"
          onChange={(event) => setQuestion(event.target.value)}
          autoComplete="off"
        />
        <button type="submit" className="primary" disabled={busy || !question.trim()}>
          Send
        </button>
      </form>
      {opened && (
        <Suspense fallback={null}>
          <PdfViewer
            token={session.token}
            docId={opened.doc_id}
            fileName={opened.file_name}
            page={opened.page}
            scanned={opened.scanned}
            onClose={() => setOpened(null)}
          />
        </Suspense>
      )}
    </section>
  );
}
