import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { SERVER_UNREACHABLE, STREAM_ENDED } from "./api";
import { WARNING_LABELS } from "./ChatPage";

const TOKEN_KEY = "idp.access_token";
const LLM_UNAVAILABLE = "The assistant cannot answer right now. Try again later.";

function base64Url(text: string): string {
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function signedInToken(): string {
  const exp = Math.floor(Date.now() / 1000) + 3600;
  const claims = { sub: "stu001", role: "student", student_id: "S001", exp };
  return [base64Url('{"alg":"HS256"}'), base64Url(JSON.stringify(claims)), "sig"].join(".");
}

interface ControlledStream {
  send: (event: unknown) => void;
  sendRaw: (text: string) => void;
  close: () => void;
  fetchMock: ReturnType<typeof vi.fn>;
}

function controlledStream(): ControlledStream {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(started) {
      controller = started;
    },
  });
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(body, { status: 200, headers: { "Content-Type": "application/x-ndjson" } }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return {
    send: (event) => controller.enqueue(encoder.encode(JSON.stringify(event) + "\n")),
    sendRaw: (text) => controller.enqueue(encoder.encode(text)),
    close: () => controller.close(),
    fetchMock,
  };
}

const DONE_ANSWER = {
  answer: "You need 50 marks to pass.",
  citations: [
    { doc_id: "reg", file_name: "regulations.pdf", page: 12, chunk_id: "reg-1" },
    { doc_id: "reg", file_name: "regulations.pdf", page: 12, chunk_id: "reg-2" },
  ],
  warnings: ["scan_warning"],
  intents: ["rules"],
};

function ask(question: string): void {
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

function answerText(): string {
  return document.querySelector(".bubble.assistant .answer-text")?.textContent ?? "";
}

beforeEach(() => {
  sessionStorage.clear();
  sessionStorage.setItem(TOKEN_KEY, signedInToken());
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("chat streaming", () => {
  it("shows answer text while it is generated, then citations and badges", async () => {
    const stream = controlledStream();
    render(<App />);
    ask("What is the pass mark?");

    expect(screen.getByText("What is the pass mark?")).toBeTruthy();
    stream.send({ type: "delta", text: "You need " });
    await waitFor(() => expect(answerText()).toBe("You need "));
    expect(document.querySelector(".stream-cursor")).not.toBeNull();
    expect(screen.queryByLabelText("Sources")).toBeNull();
    expect((screen.getByRole("button", { name: "Send" }) as HTMLButtonElement).disabled).toBe(true);

    stream.sendRaw('{"type":"delta","te');
    stream.sendRaw('xt":"50 marks"}\n');
    await waitFor(() => expect(answerText()).toBe("You need 50 marks"));

    stream.send({ type: "done", answer: DONE_ANSWER });
    stream.close();
    expect(await screen.findByText("regulations.pdf, p. 12")).toBeTruthy();
    expect(screen.getAllByText("regulations.pdf, p. 12")).toHaveLength(1);
    expect(screen.getByText(WARNING_LABELS.scan_warning)).toBeTruthy();
    expect(answerText()).toBe("You need 50 marks to pass.");
    expect(document.querySelector(".stream-cursor")).toBeNull();

    const [url, init] = stream.fetchMock.mock.calls[0];
    expect(url).toBe("/api/ask/stream");
    expect(init.headers.Authorization).toBe(`Bearer ${sessionStorage.getItem(TOKEN_KEY)}`);
    expect(JSON.parse(init.body)).toEqual({ question: "What is the pass mark?" });
  });

  it("a reset clears the text shown so far", async () => {
    const stream = controlledStream();
    render(<App />);
    ask("What is the pass mark?");

    stream.send({ type: "delta", text: "draft that was rejected" });
    await waitFor(() => expect(answerText()).toBe("draft that was rejected"));
    stream.send({ type: "reset" });
    await waitFor(() => expect(answerText()).toBe(""));
    stream.send({ type: "delta", text: "checked" });
    await waitFor(() => expect(answerText()).toBe("checked"));
    stream.close();
  });

  it("an error event shows the API message", async () => {
    const stream = controlledStream();
    render(<App />);
    ask("What is the pass mark?");

    stream.send({ type: "error", message: LLM_UNAVAILABLE });
    stream.close();
    expect((await screen.findByRole("alert")).textContent).toBe(LLM_UNAVAILABLE);
    expect(document.querySelector(".stream-cursor")).toBeNull();
  });

  it("a stream that ends without done says so", async () => {
    const stream = controlledStream();
    render(<App />);
    ask("What is the pass mark?");

    stream.send({ type: "delta", text: "half" });
    stream.close();
    expect((await screen.findByRole("alert")).textContent).toBe(STREAM_ENDED);
    expect(answerText()).toBe("");
  });

  it("server down shows the unreachable message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    render(<App />);
    ask("What is the pass mark?");

    expect((await screen.findByRole("alert")).textContent).toBe(SERVER_UNREACHABLE);
  });

  it("a 401 logs the user out", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Invalid or expired token" }), { status: 401 }),
      ),
    );
    render(<App />);
    ask("What is the pass mark?");

    expect(await screen.findByRole("button", { name: "Sign in" })).toBeTruthy();
    expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
  });
});

describe("leaving mid-answer", () => {
  it("logging out aborts the open answer stream", async () => {
    const stream = controlledStream();
    render(<App />);
    ask("What is the pass mark?");
    stream.send({ type: "delta", text: "partial" });
    await waitFor(() => expect(answerText()).toBe("partial"));

    fireEvent.click(screen.getByRole("button", { name: "Log out" }));

    const init = stream.fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.signal?.aborted).toBe(true);
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
  });
});
