import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const TOKEN_KEY = "idp.access_token";
const documentProps: { file: { url: string; httpHeaders: Record<string, string> } }[] = [];
const pageCount = { value: 20 };

vi.mock("react-pdf", () => ({
  pdfjs: { GlobalWorkerOptions: {} },
  Document: (props: {
    file: { url: string; httpHeaders: Record<string, string> };
    onLoadSuccess: (loaded: { numPages: number }) => void;
    children: ReactNode;
  }) => {
    documentProps.push({ file: props.file });
    queueMicrotask(() => props.onLoadSuccess({ numPages: pageCount.value }));
    return <div data-testid="pdf-document">{props.children}</div>;
  },
  Page: ({ pageNumber }: { pageNumber: number }) => (
    <div data-testid="pdf-page">page {pageNumber}</div>
  ),
}));

function base64Url(text: string): string {
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function signedInToken(): string {
  const exp = Math.floor(Date.now() / 1000) + 3600;
  const claims = { sub: "stu001", role: "student", student_id: "S001", exp };
  return [base64Url('{"alg":"HS256"}'), base64Url(JSON.stringify(claims)), "sig"].join(".");
}

function answerWith(warnings: string[], scanned = false): void {
  const done = {
    type: "done",
    answer: {
      answer: "Pass mark is 50.",
      citations: [{ doc_id: "reg", file_name: "regulations.pdf", page: 12, chunk_id: "reg-1", scanned }],
      warnings,
      intents: ["rules"],
    },
  };
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(new Response(JSON.stringify(done) + "\n", { status: 200 })),
  );
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: "pass mark?" } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

beforeEach(() => {
  sessionStorage.clear();
  sessionStorage.setItem(TOKEN_KEY, signedInToken());
  documentProps.length = 0;
  pageCount.value = 20;
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("citation viewer", () => {
  it("opens the cited PDF at the cited page with the token", async () => {
    render(<App />);
    answerWith([]);
    fireEvent.click(await screen.findByRole("button", { name: "regulations.pdf, p. 12" }));
    expect((await screen.findByTestId("pdf-page")).textContent).toBe("page 12");
    expect(documentProps[0].file.url).toBe("/api/docs/reg");
    expect(documentProps[0].file.httpHeaders.Authorization).toBe(`Bearer ${sessionStorage.getItem(TOKEN_KEY)}`);
  });

  it("closes with the Close button", async () => {
    render(<App />);
    answerWith([]);
    fireEvent.click(await screen.findByRole("button", { name: "regulations.pdf, p. 12" }));
    await screen.findByTestId("pdf-page");
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("shows the scan badge inside the viewer for a scanned answer", async () => {
    render(<App />);
    answerWith(["scan_warning"], true);
    fireEvent.click(await screen.findByRole("button", { name: "regulations.pdf, p. 12" }));
    const dialog = await screen.findByRole("dialog");
    await waitFor(() => expect(dialog.textContent).toContain("Scanned page"));
  });

  it("shows no scan badge for a clean citation in a scanned answer", async () => {
    render(<App />);
    answerWith(["scan_warning"], false);
    fireEvent.click(await screen.findByRole("button", { name: "regulations.pdf, p. 12" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).not.toContain("Scanned page");
  });

  it("says so when the page is beyond the PDF", async () => {
    pageCount.value = 5;
    render(<App />);
    answerWith([]);
    fireEvent.click(await screen.findByRole("button", { name: "regulations.pdf, p. 12" }));
    expect(await screen.findByText("That page is not in this PDF.")).toBeTruthy();
  });
});
