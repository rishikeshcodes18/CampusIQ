import { useEffect, useState } from "react";
import { AdminPage } from "./AdminPage";
import { ChatPage } from "./ChatPage";
import { LoginPage } from "./LoginPage";
import { clearToken, loadSession, type Session } from "./session";

export function App() {
  const [session, setSession] = useState<Session | null>(loadSession);
  const [page, setPage] = useState<"chat" | "admin">("chat");

  function handleLogout(): void {
    clearToken();
    setSession(null);
    setPage("chat");
  }

  useEffect(() => {
    if (!session) return;
    const timer = setTimeout(handleLogout, Math.max(0, session.expiresAt - Date.now()));
    return () => clearTimeout(timer);
  }, [session]);

  if (!session) return <LoginPage onLogin={setSession} />;

  return (
    <div className="app">
      <header className="top-bar">
        <span className="brand">College IDP</span>
        <nav className="nav">
          <button type="button" className={page === "chat" ? "nav-item active" : "nav-item"} onClick={() => setPage("chat")}>
            Chat
          </button>
          {session.role === "admin" && (
            <button type="button" className={page === "admin" ? "nav-item active" : "nav-item"} onClick={() => setPage("admin")}>
              Admin
            </button>
          )}
        </nav>
        <span className="who">
          {session.userId} ({session.role})
        </span>
        <button type="button" className="primary" onClick={handleLogout}>
          Log out
        </button>
      </header>
      <main className="panel">
        {page === "admin" && session.role === "admin" ? (
          <AdminPage session={session} onSessionExpired={handleLogout} />
        ) : (
          <ChatPage session={session} onSessionExpired={handleLogout} />
        )}
      </main>
    </div>
  );
}
