const TOKEN_KEY = "idp.access_token";

export type Role = "student" | "admin";

export interface Session {
  token: string;
  userId: string;
  role: Role;
  expiresAt: number;
}

interface TokenClaims {
  sub?: unknown;
  role?: unknown;
  exp?: unknown;
}

function decodeClaims(token: string): TokenClaims | null {
  const payload = token.split(".")[1];
  if (!payload) return null;
  try {
    const base64 = payload.replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64.padEnd(Math.ceil(base64.length / 4) * 4, "=");
    return JSON.parse(atob(padded)) as TokenClaims;
  } catch {
    return null;
  }
}

export function sessionFromToken(token: string, nowMs: number = Date.now()): Session | null {
  const claims = decodeClaims(token);
  if (!claims) return null;
  const { sub, role, exp } = claims;
  if (typeof sub !== "string" || typeof exp !== "number") return null;
  if (role !== "student" && role !== "admin") return null;
  const expiresAt = exp * 1000;
  if (expiresAt <= nowMs) return null;
  return { token, userId: sub, role, expiresAt };
}

export function saveToken(token: string): Session | null {
  const session = sessionFromToken(token);
  if (session) sessionStorage.setItem(TOKEN_KEY, token);
  return session;
}

export function loadSession(): Session | null {
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (!token) return null;
  const session = sessionFromToken(token);
  if (!session) clearToken();
  return session;
}

export function clearToken(): void {
  sessionStorage.removeItem(TOKEN_KEY);
}
