import { useEffect, useState, type ChangeEvent, type FormEvent } from "react";
import {
  ApiError,
  confirmDocument,
  deleteDocument,
  getAdminStatus,
  replaceDocument,
  DOC_TYPES,
  SessionExpiredError,
  uploadDocument,
  type ConfirmResult,
  type DocType,
  type UploadResult,
} from "./api";
import type { Session } from "./session";

interface AdminPageProps {
  session: Session;
  onSessionExpired: () => void;
}

export function AdminPage({ session, onSessionExpired }: AdminPageProps) {
  const [file, setFile] = useState<File | null>(null);
  const [uploaded, setUploaded] = useState<UploadResult | null>(null);
  const [docType, setDocType] = useState<DocType>("rules");
  const [added, setAdded] = useState<ConfirmResult | null>(null);
  const [pickKey, setPickKey] = useState(0);
  const [manageId, setManageId] = useState("");
  const [replaceFile, setReplaceFile] = useState<File | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [modelMismatch, setModelMismatch] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    getAdminStatus(session.token)
      .then((status) => {
        if (active) setModelMismatch(status.model_mismatch);
      })
      .catch((caught: unknown) => {
        if (active && caught instanceof SessionExpiredError) onSessionExpired();
      });
    return () => {
      active = false;
    };
  }, [session.token]);

  function fail(caught: unknown): void {
    if (caught instanceof SessionExpiredError) onSessionExpired();
    else setError(caught instanceof ApiError ? caught.message : "Something went wrong.");
  }

  function handlePick(event: ChangeEvent<HTMLInputElement>): void {
    setFile(event.target.files?.[0] ?? null);
    setUploaded(null);
    setAdded(null);
    setError(null);
  }

  async function handleUpload(event: FormEvent): Promise<void> {
    event.preventDefault();
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    setAdded(null);
    try {
      const result = await uploadDocument(session.token, file);
      setUploaded(result);
      setDocType(result.doc_type ?? "rules");
    } catch (caught) {
      fail(caught);
    } finally {
      setBusy(false);
    }
  }

  async function handleConfirm(): Promise<void> {
    if (!uploaded || busy) return;
    setBusy(true);
    setError(null);
    try {
      setAdded(await confirmDocument(session.token, uploaded.doc_id, docType));
      setUploaded(null);
      setFile(null);
      setPickKey((key) => key + 1);
    } catch (caught) {
      fail(caught);
    } finally {
      setBusy(false);
    }
  }

  async function handleReplace(event: FormEvent): Promise<void> {
    event.preventDefault();
    const docId = manageId.trim();
    if (!docId || !replaceFile || busy) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const result = await replaceDocument(session.token, docId, replaceFile);
      setNotice(
        result.unchanged
          ? `${result.doc_id} is unchanged: same file.`
          : `Replaced ${result.doc_id}: ${result.chunks} chunks are now searchable.`,
      );
    } catch (caught) {
      fail(caught);
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(): Promise<void> {
    const docId = manageId.trim();
    if (!docId || busy) return;
    if (!window.confirm(`Delete ${docId} and all its chunks?`)) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const result = await deleteDocument(session.token, docId);
      setNotice(`Deleted ${result.doc_id}: ${result.chunks_deleted} chunks removed.`);
    } catch (caught) {
      fail(caught);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="admin">
      {modelMismatch && (
        <p role="alert" className="warning-badge">
          {modelMismatch} Run <code>python -m src.cli ingest documents/ --reindex</code>. Then restart the API. Uploads are paused until then.
        </p>
      )}
      <h1>Add a document</h1>
      <form className="admin-form" onSubmit={handleUpload}>
        <label>
          PDF file
          <input key={pickKey} type="file" accept="application/pdf,.pdf" onChange={handlePick} />
        </label>
        <button type="submit" className="primary" disabled={!file || busy}>
          Upload
        </button>
      </form>
      {error && (
        <p role="alert" className="form-error">
          {error}
        </p>
      )}
      {uploaded && (
        <div className="admin-review">
          <p>
            {uploaded.file_name}: proposed type <strong>{uploaded.doc_type ?? "unknown"}</strong>
            {uploaded.course_code && <> for course {uploaded.course_code}</>}
          </p>
          {uploaded.needs_review && <span className="warning-badge">Check the type: low confidence</span>}
          {uploaded.warnings.map((warning) => (
            <span key={warning} className="warning-badge">
              {warning}
            </span>
          ))}
          <label>
            Document type
            <select value={docType} onChange={(event) => setDocType(event.target.value as DocType)}>
              {DOC_TYPES.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="primary" disabled={busy} onClick={handleConfirm}>
            Confirm and add
          </button>
        </div>
      )}
      {added && (
        <p role="status">
          Added {added.doc_id} as {added.doc_type}: {added.chunks} chunks are now searchable.
          {added.warnings.map((warning) => (
            <span key={warning} className="warning-badge">
              {warning}
            </span>
          ))}
        </p>
      )}
      <h1>Replace or delete a document</h1>
      <form className="admin-form" onSubmit={handleReplace}>
        <label>
          Document id
          <input type="text" value={manageId} onChange={(event) => setManageId(event.target.value)} />
        </label>
        <label>
          New PDF file
          <input
            type="file"
            accept="application/pdf,.pdf"
            onChange={(event) => setReplaceFile(event.target.files?.[0] ?? null)}
          />
        </label>
        <button type="submit" className="primary" disabled={!manageId.trim() || !replaceFile || busy}>
          Replace
        </button>
        <button type="button" disabled={!manageId.trim() || busy} onClick={handleDelete}>
          Delete
        </button>
      </form>
      {notice && <p role="status">{notice}</p>}
    </section>
  );
}
