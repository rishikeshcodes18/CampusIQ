import { useState, type FormEvent } from "react";
import { ApiError, login } from "./api";
import { saveToken, type Session } from "./session";

export const INVALID_TOKEN_RECEIVED = "The server sent an invalid token. Try again.";

interface LoginPageProps {
  onLogin: (session: Session) => void;
}

export function LoginPage({ onLogin }: LoginPageProps) {
  const [userId, setUserId] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const session = saveToken(await login(userId.trim(), password));
      if (session) onLogin(session);
      else setError(INVALID_TOKEN_RECEIVED);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : INVALID_TOKEN_RECEIVED);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login-page">
      <form className="panel login-form" onSubmit={handleSubmit}>
        <h1>College IDP</h1>
        <label htmlFor="user-id">User id</label>
        <input
          id="user-id"
          autoComplete="username"
          value={userId}
          onChange={(event) => setUserId(event.target.value)}
          required
        />
        <label htmlFor="password">Password</label>
        <input
          id="password"
          type="password"
          autoComplete="current-password"
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          required
        />
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </main>
  );
}
