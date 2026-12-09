import { useEffect, useMemo, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import { API_BASE } from "./api";
import { WARNING_LABELS } from "./ChatPage";

pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

export const PDF_LOAD_FAILED = "The PDF could not be opened.";
export const PDF_PAGE_MISSING = "That page is not in this PDF.";

interface PdfViewerProps {
  token: string;
  docId: string;
  fileName: string | null;
  page: number;
  scanned: boolean;
  onClose: () => void;
}

export function PdfViewer({ token, docId, fileName, page, scanned, onClose }: PdfViewerProps) {
  const [pageCount, setPageCount] = useState<number | null>(null);
  const [failed, setFailed] = useState(false);
  const file = useMemo(
    () => ({
      url: `${API_BASE}/docs/${encodeURIComponent(docId)}`,
      httpHeaders: { Authorization: `Bearer ${token}` },
    }),
    [docId, token],
  );

  useEffect(() => {
    function closeOnEscape(event: KeyboardEvent): void {
      if (event.key === "Escape") onClose();
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  const pageMissing = pageCount !== null && page > pageCount;

  return (
    <div className="pdf-backdrop" role="dialog" aria-modal="true" aria-label="Source PDF">
      <div className="pdf-panel">
        <header className="pdf-header">
          <span className="pdf-title">
            {fileName ?? docId}, p. {page}
          </span>
          {scanned && <span className="warning-badge">{WARNING_LABELS.scan_warning}</span>}
          <button type="button" className="pdf-close" onClick={onClose}>
            Close
          </button>
        </header>
        <div className="pdf-body">
          {failed && (
            <p className="form-error" role="alert">
              {PDF_LOAD_FAILED}
            </p>
          )}
          {pageMissing && (
            <p className="form-error" role="alert">
              {PDF_PAGE_MISSING}
            </p>
          )}
          {!failed && !pageMissing && (
            <Document
              file={file}
              onLoadSuccess={({ numPages }) => setPageCount(numPages)}
              onLoadError={() => setFailed(true)}
              loading={<p className="thinking">Loading PDF…</p>}
              error={null}
            >
              <Page pageNumber={page} width={720} renderTextLayer={false} renderAnnotationLayer={false} />
            </Document>
          )}
        </div>
      </div>
    </div>
  );
}
