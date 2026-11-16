import React, { useState, useRef } from "react";
import {
  UploadIcon,
  SearchIcon,
  FileTextIcon,
  FileSpreadsheetIcon,
  HistoryIcon,
  TrashIcon,
  RestoreIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  XIcon,
  LayersIcon
} from "./Icons";

export default function DocumentLibraryView({
  documents = [],
  docsLoading,
  docsError,
  currentUser,
  file,
  setFile,
  uploading,
  uploadFeedback,
  setUploadFeedback,
  handleUpload,
  targetUploadDoc,
  setTargetUploadDoc,
  handleDelete,
  handleRestore,
  deletingDoc,
  restoringDoc,
  docActionStatus,
  showDeleted,
  setShowDeleted,
  expandedVersions,
  versionHistories,
  loadingVersions,
  toggleVersionHistory,
  formatFileSize,
  formatDate
}) {
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedTypeFilter, setSelectedTypeFilter] = useState("all");
  const [isDragOver, setIsDragOver] = useState(false);
  const [historyModalDoc, setHistoryModalDoc] = useState(null);
  const [confirmDeleteDoc, setConfirmDeleteDoc] = useState(null);
  const fileInputRef = useRef(null);

  const isViewer = currentUser?.role === "viewer";
  const isContributor = currentUser?.role === "contributor";
  const isAdmin = currentUser?.role === "admin";

  // Clean filename helper to remove double extensions (e.g., .pdf.pdf)
  const sanitizeDisplayName = (name) => {
    if (!name) return "Untitled";
    return name.replace(/(\.[a-zA-Z0-9]+)\1+$/i, "$1");
  };

  // Drag and drop handlers
  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
      setUploadFeedback(null);
    }
  };

  // Filter documents
  const filteredDocuments = documents.filter((doc) => {
    const name = (doc.name || doc.filename || "").toLowerCase();
    const query = searchQuery.toLowerCase().trim();
    const matchesSearch = !query || name.includes(query);

    const docType = (doc.doc_type || "pdf").toLowerCase();
    const matchesType = selectedTypeFilter === "all" || docType === selectedTypeFilter.toLowerCase();

    return matchesSearch && matchesType;
  });

  const getDocIcon = (type) => {
    const t = (type || "").toLowerCase();
    if (t === "xlsx") return <FileSpreadsheetIcon size={18} className="text-green" />;
    return <FileTextIcon size={18} className={t === "docx" ? "text-blue" : "text-red"} />;
  };

  return (
    <div className="library-container">
      {/* Upload Zone (For Contributors and Admins) */}
      {!isViewer && (
        <div className="library-upload-card">
          <div className="upload-card-header">
            <div>
              <h3 className="upload-title">
                {targetUploadDoc
                  ? `Upload Revision for "${sanitizeDisplayName(targetUploadDoc.name || targetUploadDoc.filename)}"`
                  : "Ingest New Document"}
              </h3>
              <p className="upload-subtext">
                {targetUploadDoc ? (
                  <span>
                    Uploading this file will index Version {(targetUploadDoc.version || 1) + 1} and mark current active chunks as superseded.{" "}
                    <button
                      type="button"
                      className="link-btn-danger"
                      onClick={() => setTargetUploadDoc(null)}
                    >
                      Cancel Revision
                    </button>
                  </span>
                ) : (
                  "Drag & drop PDF, Word (DOCX), Excel (XLSX), or Plain Text files up to 10 MB. Local OCR extracts scanned images automatically."
                )}
              </p>
            </div>
          </div>

          {/* Drag & Drop Box */}
          <div
            className={`drag-drop-zone ${isDragOver ? "drag-over" : ""} ${file ? "has-file" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.xlsx,.txt"
              className="hidden-file-input"
              onChange={(e) => {
                setFile(e.target.files?.[0] || null);
                setUploadFeedback(null);
              }}
              disabled={uploading}
            />

            {file ? (
              <div className="selected-file-preview">
                {getDocIcon(file.name.split(".").pop())}
                <div className="selected-file-meta">
                  <span className="selected-file-name">{file.name}</span>
                  <span className="selected-file-size">{formatFileSize(file.size)}</span>
                </div>
                <button
                  type="button"
                  className="remove-selected-file-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    setFile(null);
                  }}
                >
                  <XIcon size={14} />
                </button>
              </div>
            ) : (
              <div className="drop-prompt">
                <UploadIcon size={28} className="upload-cloud-icon" />
                <span className="drop-title">
                  Choose a file or drag & drop it here
                </span>
                <span className="drop-subtitle">
                  Supports PDF, DOCX, XLSX, TXT (Max 10 MB per document)
                </span>
              </div>
            )}
          </div>

          {/* Upload Button & Action Controls */}
          <div className="upload-action-row">
            <button
              type="button"
              className="upload-submit-btn"
              onClick={handleUpload}
              disabled={!file || uploading}
            >
              {uploading ? (
                <>
                  <span className="spinner-icon" aria-hidden="true" />
                  <span>Processing & Indexing...</span>
                </>
              ) : targetUploadDoc ? (
                <>
                  <LayersIcon size={16} />
                  <span>Publish Version {(targetUploadDoc.version || 1) + 1}</span>
                </>
              ) : (
                <>
                  <UploadIcon size={16} />
                  <span>Upload & Index Document</span>
                </>
              )}
            </button>
          </div>

          {/* Upload Feedback Alert */}
          {uploadFeedback && (
            <div
              className={`upload-feedback-banner ${
                uploadFeedback.type === "success"
                  ? uploadFeedback.isDuplicate
                    ? "feedback-duplicate"
                    : "feedback-success"
                  : "feedback-error"
              }`}
            >
              <div className="feedback-icon-col">
                {uploadFeedback.type === "success" ? (
                  <CheckCircleIcon size={18} />
                ) : (
                  <AlertCircleIcon size={18} />
                )}
              </div>
              <div className="feedback-body-col">
                <div className="feedback-headline">
                  {uploadFeedback.type === "success"
                    ? uploadFeedback.isDuplicate
                      ? "Idempotent Upload (Duplicate Content)"
                      : "Document Successfully Processed"
                    : "Ingestion Failed"}
                </div>
                <div className="feedback-desc">{uploadFeedback.message}</div>
                {uploadFeedback.type === "success" && !uploadFeedback.isDuplicate && (
                  <div className="feedback-stats">
                    {uploadFeedback.version && (
                      <span className="meta-item">Version: <strong>v{uploadFeedback.version}</strong></span>
                    )}
                    {uploadFeedback.pagesProcessed !== null && (
                      <span className="meta-item">Pages: <strong>{uploadFeedback.pagesProcessed}</strong></span>
                    )}
                    {uploadFeedback.chunksCreated !== null && (
                      <span className="meta-item">Chunks Created: <strong>{uploadFeedback.chunksCreated}</strong></span>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Document Library Management Table */}
      <div className="library-table-card">
        {/* Table Filter Controls Header */}
        <div className="table-controls-header">
          <div className="search-filter-box">
            <SearchIcon size={16} className="search-input-icon" />
            <input
              type="text"
              className="table-search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by filename or title..."
            />
            {searchQuery && (
              <button
                type="button"
                className="clear-search-btn"
                onClick={() => setSearchQuery("")}
              >
                <XIcon size={14} />
              </button>
            )}
          </div>

          <div className="filter-dropdowns-group">
            {/* Format Filter */}
            <select
              className="table-filter-select"
              value={selectedTypeFilter}
              onChange={(e) => setSelectedTypeFilter(e.target.value)}
            >
              <option value="all">All Formats</option>
              <option value="pdf">PDF Documents</option>
              <option value="docx">Word (.docx)</option>
              <option value="xlsx">Excel (.xlsx)</option>
              <option value="txt">Plain Text (.txt)</option>
            </select>

            {/* Show Deleted Toggle */}
            <label className="show-deleted-label">
              <input
                type="checkbox"
                checked={showDeleted}
                onChange={(e) => setShowDeleted(e.target.checked)}
                className="deleted-checkbox"
              />
              <span>Show Soft-Deleted</span>
            </label>
          </div>
        </div>

        {/* Global Action Status Message */}
        {docActionStatus && (
          <div className="doc-action-status-banner">
            <span>{docActionStatus}</span>
          </div>
        )}

        {/* Document Listing Table */}
        {docsLoading ? (
          <div className="table-loading-state">
            <span className="spinner-icon" />
            <span>Loading document registry...</span>
          </div>
        ) : docsError ? (
          <div className="table-error-state">
            <AlertCircleIcon size={20} />
            <span>{docsError}</span>
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div className="table-empty-state">
            <FileTextIcon size={36} className="empty-table-icon" />
            <h4>No documents found</h4>
            <p>
              {searchQuery || selectedTypeFilter !== "all"
                ? "No documents match your active search filters."
                : "No documents have been indexed yet in this workspace."}
            </p>
          </div>
        ) : (
          <div className="table-responsive">
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th>Document Name</th>
                  <th>Type</th>
                  <th>Version</th>
                  <th>Size</th>
                  <th>Owner</th>
                  <th>Uploaded</th>
                  <th>Status</th>
                  <th className="text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredDocuments.map((doc) => {
                  const docId = doc.document_id || doc.filename;
                  const isSoftDeleted = doc.status === "soft_deleted";
                  const docType = (doc.doc_type || "pdf").toUpperCase();
                  const canModify = isAdmin || (isContributor && doc.owner_id === currentUser?.id);

                  return (
                    <tr
                      key={docId}
                      className={`doc-table-row ${isSoftDeleted ? "row-soft-deleted" : ""}`}
                    >
                      <td className="doc-name-cell">
                        <div className="doc-name-flex">
                          {getDocIcon(doc.doc_type)}
                          <span
                            className="doc-primary-title"
                            title={doc.name || doc.filename}
                          >
                            {sanitizeDisplayName(doc.name || doc.filename)}
                          </span>
                        </div>
                      </td>
                      <td>
                        <span className={`file-badge badge-${docType.toLowerCase()}`}>
                          {docType}
                        </span>
                      </td>
                      <td>
                        <span className="version-tag">v{doc.version || 1}</span>
                      </td>
                      <td>{formatFileSize(doc.size)}</td>
                      <td>
                        <span className="owner-tag">
                          {doc.owner_id === currentUser?.id ? "You" : doc.owner_id || "System"}
                        </span>
                      </td>
                      <td className="table-time-cell">{formatDate(doc.created_at)}</td>
                      <td>
                        <span className={`status-pill status-${doc.status}`}>
                          {doc.status}
                        </span>
                      </td>
                      <td className="actions-cell text-right">
                        <div className="action-buttons-group">
                          {/* Version History Action */}
                          <button
                            type="button"
                            className="table-action-btn"
                            title="View Revision History"
                            onClick={() => {
                              setHistoryModalDoc(doc);
                              toggleVersionHistory(docId);
                            }}
                          >
                            <HistoryIcon size={15} />
                            <span>History</span>
                          </button>

                          {/* Upload Version Action */}
                          {!isViewer && !isSoftDeleted && (
                            <button
                              type="button"
                              className="table-action-btn"
                              title="Upload New Version"
                              onClick={() => {
                                setTargetUploadDoc(doc);
                                window.scrollTo({ top: 0, behavior: "smooth" });
                              }}
                            >
                              <UploadIcon size={15} />
                              <span>New Ver</span>
                            </button>
                          )}

                          {/* Delete or Restore Action */}
                          {canModify && (
                            <>
                              {isSoftDeleted ? (
                                <button
                                  type="button"
                                  className="table-action-btn text-green"
                                  title="Restore Document to Active Retrieval"
                                  onClick={() => handleRestore(doc)}
                                  disabled={restoringDoc === docId}
                                >
                                  <RestoreIcon size={15} />
                                  <span>{restoringDoc === docId ? "Restoring..." : "Restore"}</span>
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="table-action-btn text-red"
                                  title="Soft-Delete Document"
                                  onClick={() => setConfirmDeleteDoc(doc)}
                                  disabled={deletingDoc === docId}
                                >
                                  <TrashIcon size={15} />
                                  <span>{deletingDoc === docId ? "Deleting..." : "Delete"}</span>
                                </button>
                              )}
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Version History Modal */}
      {historyModalDoc && (
        <div className="modal-backdrop" onClick={() => setHistoryModalDoc(null)}>
          <div className="modal-dialog" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title-row">
                <HistoryIcon size={18} className="text-primary-blue" />
                <h3>Revision History: {sanitizeDisplayName(historyModalDoc.name || historyModalDoc.filename)}</h3>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setHistoryModalDoc(null)}
              >
                <XIcon size={16} />
              </button>
            </div>

            <div className="modal-body">
              {loadingVersions[historyModalDoc.document_id] ? (
                <div className="modal-loading">
                  <span className="spinner-icon" />
                  <span>Loading version records from repository...</span>
                </div>
              ) : !versionHistories[historyModalDoc.document_id] || versionHistories[historyModalDoc.document_id].length === 0 ? (
                <div className="modal-empty">
                  No historical versions registered for this document.
                </div>
              ) : (
                <div className="version-table-wrapper">
                  <table className="version-history-table">
                    <thead>
                      <tr>
                        <th>Version</th>
                        <th>Original Filename</th>
                        <th>Status</th>
                        <th>File Size</th>
                        <th>Indexed Chunks</th>
                        <th>Created Date</th>
                      </tr>
                    </thead>
                    <tbody>
                      {versionHistories[historyModalDoc.document_id].map((v) => {
                        const isCurrent = v.version_id === historyModalDoc.current_version_id;
                        return (
                          <tr
                            key={v.version_id}
                            className={isCurrent ? "row-current-active" : ""}
                          >
                            <td>
                              <span className="modal-ver-badge">v{v.version_number}</span>
                              {isCurrent && <span className="active-marker"> (current active)</span>}
                            </td>
                            <td className="version-fn-cell">{v.original_filename}</td>
                            <td>
                              <span className={`status-pill status-${v.lifecycle_status}`}>
                                {v.lifecycle_status}
                              </span>
                            </td>
                            <td>{formatFileSize(v.file_size)}</td>
                            <td>{v.chunks_count}</td>
                            <td>{formatDate(v.created_at)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setHistoryModalDoc(null)}
              >
                Close History
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Confirmation Dialog for Soft Deletion */}
      {confirmDeleteDoc && (
        <div className="modal-backdrop" onClick={() => setConfirmDeleteDoc(null)}>
          <div className="modal-dialog modal-sm" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title-row">
                <AlertCircleIcon size={18} className="text-red" />
                <h3>Confirm Soft Deletion</h3>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setConfirmDeleteDoc(null)}
              >
                <XIcon size={16} />
              </button>
            </div>

            <div className="modal-body">
              <p>
                Are you sure you want to soft-delete{" "}
                <strong>"{sanitizeDisplayName(confirmDeleteDoc.name || confirmDeleteDoc.filename)}"</strong>?
              </p>
              <div className="warning-callout">
                The document and its active chunks will be safely excluded from hybrid retrieval and agentic QA queries. Its historical revisions remain preserved in storage for one-click restoration.
              </div>
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setConfirmDeleteDoc(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="danger-btn"
                onClick={() => {
                  handleDelete(confirmDeleteDoc);
                  setConfirmDeleteDoc(null);
                }}
              >
                Confirm Soft Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
