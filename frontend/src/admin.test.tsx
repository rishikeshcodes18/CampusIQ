import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const TOKEN_KEY = "idp.access_token";

function base64Url(text: string): string {
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function tokenFor(role: "student" | "admin"): string {
  const exp = Math.floor(Date.now() / 1000) + 3600;
  const claims = { sub: "u1", role, student_id: null, exp };
  return [base64Url('{"alg":"HS256"}'), base64Url(JSON.stringify(claims)), "sig"].join(".");
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const CLEAN_STATUS = { model_mismatch: null };

const UPLOADED = {
  doc_id: "circular_may",
  file_name: "circular_may.pdf",
  doc_type: "circular",
  course_code: null,
  needs_review: true,
  warnings: ["multiple courses found, split this PDF"],
};

beforeEach(() => sessionStorage.clear());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("admin page", () => {
  it("is hidden from students", () => {
    sessionStorage.setItem(TOKEN_KEY, tokenFor("student"));
    render(<App />);
    expect(screen.queryByRole("button", { name: "Admin" })).toBeNull();
  });

  it("uploads, shows the proposed type, and confirms the chosen type", async () => {
    sessionStorage.setItem(TOKEN_KEY, tokenFor("admin"));
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json(CLEAN_STATUS))
      .mockResolvedValueOnce(json(UPLOADED))
      .mockResolvedValueOnce(
        json({ doc_id: "circular_may", doc_type: "rules", course_code: null, chunks: 4, warnings: [] }),
      );
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Admin" }));
    const file = new File(["%PDF-1.4"], "circular_may.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("PDF file"), { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    expect(await screen.findByText(/proposed type/)).toBeTruthy();
    expect(screen.getByText("Check the type: low confidence")).toBeTruthy();
    expect(screen.getByText("multiple courses found, split this PDF")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Document type"), { target: { value: "rules" } });
    fireEvent.click(screen.getByRole("button", { name: "Confirm and add" }));
    expect(await screen.findByRole("status")).toBeTruthy();
    const [url, init] = fetchMock.mock.calls[2] as [string, RequestInit];
    expect(url).toBe("/api/admin/docs/circular_may/confirm");
    expect(JSON.parse(init.body as string)).toEqual({ doc_type: "rules" });
    expect((init.headers as Record<string, string>).Authorization).toMatch(/^Bearer /);
  });

  it("shows the server's message when the upload is refused", async () => {
    sessionStorage.setItem(TOKEN_KEY, tokenFor("admin"));
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(json(CLEAN_STATUS))
        .mockResolvedValueOnce(json({ detail: "A document with this name already exists" }, 409)),
    );
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Admin" }));
    const file = new File(["%PDF-1.4"], "a.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("PDF file"), { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("already exists"));
  });

  it("replaces and deletes a document by id", async () => {
    sessionStorage.setItem(TOKEN_KEY, tokenFor("admin"));
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json(CLEAN_STATUS))
      .mockResolvedValueOnce(
        json({ doc_id: "circular_may", doc_type: "circular", course_code: null, chunks: 3, unchanged: false, warnings: [] }),
      )
      .mockResolvedValueOnce(json({ doc_id: "circular_may", chunks_deleted: 3 }));
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("confirm", vi.fn().mockReturnValue(true));
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Admin" }));
    fireEvent.change(screen.getByLabelText("Document id"), { target: { value: "circular_may" } });
    const file = new File(["%PDF-1.4"], "circular_may.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("New PDF file"), { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Replace" }));
    expect(await screen.findByText(/Replaced circular_may/)).toBeTruthy();
    const [url, init] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(url).toBe("/api/admin/docs/circular_may");
    expect(init.method).toBe("PUT");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(await screen.findByText(/Deleted circular_may: 3 chunks removed/)).toBeTruthy();
    expect((fetchMock.mock.calls[2] as [string, RequestInit])[1].method).toBe("DELETE");
  });

  it("warns when the embedding model does not match the index", async () => {
    sessionStorage.setItem(TOKEN_KEY, tokenFor("admin"));
    const message = "Index was built with embedding model 'a' but config uses 'b'. Reindex all documents.";
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json({ model_mismatch: message })));
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Admin" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Reindex all documents.");
    expect(alert.textContent).toContain("--reindex");
    expect(alert.textContent).toContain("restart the API");
  });

  it("shows no mismatch warning when the model matches", async () => {
    sessionStorage.setItem(TOKEN_KEY, tokenFor("admin"));
    const fetchMock = vi.fn().mockResolvedValue(json(CLEAN_STATUS));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Admin" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
