export const API_BASE = "/api";

export const SERVER_UNREACHABLE = "Cannot reach the server. Check that the API is running.";
export const LOGIN_FAILED = "Login failed. Try again.";

export class ApiError extends Error {}

interface TokenResponse {
  access_token: string;
  token_type: "bearer";
}

async function errorMessage(response: Response, fallback: string): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    return typeof body.detail === "string" ? body.detail : fallback;
  } catch {
    return fallback;
  }
}

export async function login(userId: string, password: string): Promise<string> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId, password }),
    });
  } catch {
    throw new ApiError(SERVER_UNREACHABLE);
  }
  if (!response.ok) {
    const fallback = response.status >= 500 ? SERVER_UNREACHABLE : LOGIN_FAILED;
    throw new ApiError(await errorMessage(response, fallback));
  }
  const body = (await response.json()) as TokenResponse;
  return body.access_token;
}

export const ASK_FAILED = "The question could not be answered. Try again.";
export const SESSION_EXPIRED = "Your session has ended. Sign in again.";
export const STREAM_ENDED = "The answer stopped before it finished. Try again.";

export class SessionExpiredError extends ApiError {}

export interface Citation {
  doc_id: string;
  file_name: string | null;
  page: number;
  chunk_id: string;
  scanned: boolean;
}

export type WarningKey = "scan_warning" | "attendance_not_checked";

export interface AnswerResponse {
  answer: string;
  citations: Citation[];
  warnings: WarningKey[];
  intents: string[];
}

type StreamEvent =
  | { type: "delta"; text: string }
  | { type: "reset" }
  | { type: "done"; answer: AnswerResponse }
  | { type: "error"; message: string };

export interface StreamHandlers {
  onDelta: (text: string) => void;
  onReset: () => void;
}

async function* ndjsonEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffered = "";
  for (;;) {
    const { done, value } = await reader.read();
    buffered += decoder.decode(value, { stream: !done });
    const lines = buffered.split("\n");
    buffered = lines.pop() ?? "";
    for (const line of lines) {
      if (line.trim()) yield JSON.parse(line) as StreamEvent;
    }
    if (done) break;
  }
  if (buffered.trim()) yield JSON.parse(buffered) as StreamEvent;
}

async function openAskStream(
  token: string,
  question: string,
  signal: AbortSignal,
): Promise<ReadableStream<Uint8Array>> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/ask/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch {
    throw new ApiError(SERVER_UNREACHABLE);
  }
  if (response.status === 401) throw new SessionExpiredError(SESSION_EXPIRED);
  if (!response.ok || !response.body) {
    const fallback = response.status >= 500 ? SERVER_UNREACHABLE : ASK_FAILED;
    throw new ApiError(await errorMessage(response, fallback));
  }
  return response.body;
}

export async function askStream(
  token: string,
  question: string,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<AnswerResponse> {
  const body = await openAskStream(token, question, signal);
  try {
    for await (const event of ndjsonEvents(body)) {
      if (event.type === "delta") handlers.onDelta(event.text);
      else if (event.type === "reset") handlers.onReset();
      else if (event.type === "done") return event.answer;
      else throw new ApiError(event.message);
    }
  } catch (caught) {
    if (caught instanceof ApiError) throw caught;
    throw new ApiError(STREAM_ENDED);
  }
  throw new ApiError(STREAM_ENDED);
}

export const UPLOAD_FAILED = "The upload failed. Try again.";
export const CONFIRM_FAILED = "The document could not be added. Try again.";

export const DOC_TYPES = ["rules", "syllabus", "calendar", "pyq", "circular"] as const;
export type DocType = (typeof DOC_TYPES)[number];

export interface UploadResult {
  doc_id: string;
  file_name: string;
  doc_type: DocType | null;
  course_code: string | null;
  needs_review: boolean;
  warnings: string[];
}

export interface ConfirmResult {
  doc_id: string;
  doc_type: DocType;
  course_code: string | null;
  chunks: number;
  warnings: string[];
}

async function sendAdminRequest<T>(
  path: string,
  init: RequestInit,
  token: string,
  fallback: string,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { ...init.headers, Authorization: `Bearer ${token}` },
    });
  } catch {
    throw new ApiError(SERVER_UNREACHABLE);
  }
  if (response.status === 401) throw new SessionExpiredError(SESSION_EXPIRED);
  if (!response.ok) {
    throw new ApiError(await errorMessage(response, response.status >= 500 ? SERVER_UNREACHABLE : fallback));
  }
  return (await response.json()) as T;
}

export function uploadDocument(token: string, file: File): Promise<UploadResult> {
  const form = new FormData();
  form.append("file", file);
  return sendAdminRequest<UploadResult>("/admin/upload", { method: "POST", body: form }, token, UPLOAD_FAILED);
}

export function confirmDocument(token: string, docId: string, docType: DocType): Promise<ConfirmResult> {
  return sendAdminRequest<ConfirmResult>(
    `/admin/docs/${encodeURIComponent(docId)}/confirm`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_type: docType }),
    },
    token,
    CONFIRM_FAILED,
  );
}

export const REPLACE_FAILED = "The document could not be replaced. Try again.";
export const DELETE_FAILED = "The document could not be deleted. Try again.";

export interface ReplaceResult {
  doc_id: string;
  doc_type: DocType;
  course_code: string | null;
  chunks: number;
  unchanged: boolean;
  warnings: string[];
}

export interface DeleteResult {
  doc_id: string;
  chunks_deleted: number;
}

export function replaceDocument(token: string, docId: string, file: File): Promise<ReplaceResult> {
  const form = new FormData();
  form.append("file", file);
  return sendAdminRequest<ReplaceResult>(
    `/admin/docs/${encodeURIComponent(docId)}`,
    { method: "PUT", body: form },
    token,
    REPLACE_FAILED,
  );
}

export function deleteDocument(token: string, docId: string): Promise<DeleteResult> {
  return sendAdminRequest<DeleteResult>(
    `/admin/docs/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
    token,
    DELETE_FAILED,
  );
}

export const STATUS_FAILED = "The index status could not be loaded.";

export interface AdminStatus {
  model_mismatch: string | null;
}

export function getAdminStatus(token: string): Promise<AdminStatus> {
  return sendAdminRequest<AdminStatus>("/admin/status", { method: "GET" }, token, STATUS_FAILED);
}
