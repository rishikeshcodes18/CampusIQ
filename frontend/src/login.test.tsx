import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { SERVER_UNREACHABLE } from "./api";
import { INVALID_TOKEN_RECEIVED } from "./LoginPage";
import { loadSession, sessionFromToken } from "./session";

const TOKEN_KEY = "idp.access_token";
const WRONG_LOGIN = "Wrong user id or password";

function base64Url(text: string): string {
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function makeToken(claims: Record<string, unknown>): string {
  return [base64Url('{"alg":"HS256","typ":"JWT"}'), base64Url(JSON.stringify(claims)), "sig"].join(".");
}

function validToken(role: "student" | "admin" = "student"): string {
  const exp = Math.floor(Date.now() / 1000) + 3600;
  return makeToken({ sub: "stu001", role, student_id: "S001", iat: exp - 7200, exp });
}

function mockFetch(status: number, body: unknown): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function submitLogin(userId: string, password: string): void {
  fireEvent.change(screen.getByLabelText("User id"), { target: { value: userId } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

beforeEach(() => {
  sessionStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("login", () => {
  it("stores the token and shows the signed-in page", async () => {
    const token = validToken();
    const fetchMock = mockFetch(200, { access_token: token, token_type: "bearer" });
    render(<App />);

    submitLogin("stu001", "secret");

    expect(await screen.findByRole("button", { name: "Log out" })).toBeTruthy();
    expect(sessionStorage.getItem(TOKEN_KEY)).toBe(token);
    expect(screen.getByText("stu001 (student)")).toBeTruthy();
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/login");
    expect(JSON.parse(init.body)).toEqual({ user_id: "stu001", password: "secret" });
  });

  it("logout clears the token and returns to the login page", async () => {
    sessionStorage.setItem(TOKEN_KEY, validToken("admin"));
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "Log out" }));

    expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
  });

  it("wrong password shows the API message and stores nothing", async () => {
    mockFetch(401, { detail: WRONG_LOGIN });
    render(<App />);

    submitLogin("stu001", "bad");

    expect((await screen.findByRole("alert")).textContent).toBe(WRONG_LOGIN);
    expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
  });

  it("server down shows the unreachable message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    render(<App />);

    submitLogin("stu001", "secret");

    expect((await screen.findByRole("alert")).textContent).toBe(SERVER_UNREACHABLE);
    expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
  });

  it("proxy error with no body shows the unreachable message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 500 })));
    render(<App />);

    submitLogin("stu001", "secret");

    expect((await screen.findByRole("alert")).textContent).toBe(SERVER_UNREACHABLE);
  });

  it("a token that cannot be read is not stored", async () => {
    mockFetch(200, { access_token: "not-a-jwt", token_type: "bearer" });
    render(<App />);

    submitLogin("stu001", "secret");

    expect((await screen.findByRole("alert")).textContent).toBe(INVALID_TOKEN_RECEIVED);
    expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
  });
});

describe("session", () => {
  it("an expired stored token is cleared on load", () => {
    const exp = Math.floor(Date.now() / 1000) - 10;
    sessionStorage.setItem(TOKEN_KEY, makeToken({ sub: "stu001", role: "student", exp }));

    expect(loadSession()).toBeNull();
    expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
  });

  it("a token that expires while signed in logs the user out", () => {
    vi.useFakeTimers();
    try {
      const exp = Math.floor(Date.now() / 1000) + 60;
      sessionStorage.setItem(TOKEN_KEY, makeToken({ sub: "stu001", role: "student", exp }));
      render(<App />);
      expect(screen.getByRole("button", { name: "Log out" })).toBeTruthy();

      act(() => {
        vi.advanceTimersByTime(61_000);
      });

      expect(sessionStorage.getItem(TOKEN_KEY)).toBeNull();
      expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });

  it("an unknown role is rejected", () => {
    const exp = Math.floor(Date.now() / 1000) + 3600;
    expect(sessionFromToken(makeToken({ sub: "x", role: "staff", exp }))).toBeNull();
  });
});
