import React, { useState, useEffect } from "react";
import {
  FileTextIcon,
  CheckCircleIcon,
  SparklesIcon,
  ActivityIcon,
  ClockIcon,
  UploadIcon,
  LayersIcon,
  ChevronRightIcon
} from "./Icons";

export default function DashboardView({
  documents = [],
  activeDocuments = [],
  currentUser,
  setActiveTab,
  recentQueries = [],
  healthStatus = "healthy",
  formatFileSize,
  formatDate
}) {
  const totalDocs = documents.length;
  const activeDocs = activeDocuments.length;
  const deletedDocs = documents.filter((d) => d.status === "soft_deleted").length;
  const totalVersions = documents.reduce((acc, d) => acc + (d.total_versions || 1), 0);

  // Compute breakdown by file type
  const pdfCount = documents.filter((d) => (d.doc_type || "").toLowerCase() === "pdf").length;
  const docxCount = documents.filter((d) => (d.doc_type || "").toLowerCase() === "docx").length;
  const xlsxCount = documents.filter((d) => (d.doc_type || "").toLowerCase() === "xlsx").length;
  const txtCount = documents.filter((d) => (d.doc_type || "").toLowerCase() === "txt").length;

  const recentUploads = [...documents]
    .sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0))
    .slice(0, 5);

  return (
    <div className="dashboard-container">
      {/* Welcome Banner */}
      <div className="dashboard-welcome-card">
        <div className="welcome-text">
          <h2>Welcome back, {currentUser?.email?.split("@")[0] || "User"}</h2>
          <p>
            Your enterprise knowledge workspace is operating normally in tenant{" "}
            <strong>{currentUser?.tenant_id}</strong>. Explore grounded intelligence or manage documents.
          </p>
        </div>
        <div className="welcome-actions">
          <button
            type="button"
            className="primary-action-btn"
            onClick={() => setActiveTab("workspace")}
          >
            <SparklesIcon size={16} />
            <span>Open AI Workspace</span>
          </button>
          {currentUser?.role !== "viewer" && (
            <button
              type="button"
              className="secondary-action-btn"
              onClick={() => setActiveTab("library")}
            >
              <UploadIcon size={16} />
              <span>Upload Document</span>
            </button>
          )}
        </div>
      </div>

      {/* KPI Statistic Cards */}
      <div className="stats-grid">
        {/* Card 1: Total Documents */}
        <div className="stat-card">
          <div className="stat-header">
            <span className="stat-title">Indexed Documents</span>
            <div className="stat-icon-wrapper icon-blue">
              <FileTextIcon size={18} />
            </div>
          </div>
          <div className="stat-value">{totalDocs}</div>
          <div className="stat-meta">
            <span className="stat-highlight">{activeDocs} active</span> • {deletedDocs} soft-deleted
          </div>
          <div className="stat-progress-bar">
            <div
              className="stat-progress-fill"
              style={{ width: `${totalDocs > 0 ? (activeDocs / totalDocs) * 100 : 0}%` }}
            />
          </div>
        </div>

        {/* Card 2: Document Versions */}
        <div className="stat-card">
          <div className="stat-header">
            <span className="stat-title">Total Versions</span>
            <div className="stat-icon-wrapper icon-indigo">
              <LayersIcon size={18} />
            </div>
          </div>
          <div className="stat-value">{totalVersions}</div>
          <div className="stat-meta">
            Revision tracking active with SHA-256 deduplication
          </div>
        </div>

        {/* Card 3: Backend Health */}
        <div className="stat-card">
          <div className="stat-header">
            <span className="stat-title">Backend Service Health</span>
            <div className="stat-icon-wrapper icon-green">
              <CheckCircleIcon size={18} />
            </div>
          </div>
          <div className="stat-value text-green">
            {healthStatus === "healthy" ? "100% Operational" : "Degraded"}
          </div>
          <div className="stat-meta">
            FastAPI + ChromaDB + n8n automation healthy
          </div>
        </div>

        {/* Card 4: Recent Queries */}
        <div className="stat-card">
          <div className="stat-header">
            <span className="stat-title">Session Query Activity</span>
            <div className="stat-icon-wrapper icon-amber">
              <ActivityIcon size={18} />
            </div>
          </div>
          <div className="stat-value">{recentQueries.length}</div>
          <div className="stat-meta">
            {recentQueries.length > 0
              ? `Last query: ${recentQueries[0]?.workflow || "agentic"} mode`
              : "No queries submitted in this session"}
          </div>
        </div>
      </div>

      {/* Two-Column Detail Grid */}
      <div className="dashboard-content-grid">
        {/* Left Column: Recent Uploads */}
        <div className="content-card">
          <div className="card-header-row">
            <div>
              <h3 className="card-heading">Recent Document Ingestions</h3>
              <p className="card-subtext">Latest files processed into the vector repository</p>
            </div>
            <button
              type="button"
              className="link-view-all"
              onClick={() => setActiveTab("library")}
            >
              View All Documents
              <ChevronRightIcon size={14} />
            </button>
          </div>

          {recentUploads.length === 0 ? (
            <div className="dashboard-empty-state">
              <FileTextIcon size={32} className="empty-icon" />
              <p>No documents indexed yet in this tenant.</p>
              {currentUser?.role !== "viewer" && (
                <button
                  type="button"
                  className="secondary-action-btn mt-2"
                  onClick={() => setActiveTab("library")}
                >
                  Upload your first document
                </button>
              )}
            </div>
          ) : (
            <div className="table-responsive">
              <table className="enterprise-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Type</th>
                    <th>Version</th>
                    <th>Size</th>
                    <th>Status</th>
                    <th>Ingested</th>
                  </tr>
                </thead>
                <tbody>
                  {recentUploads.map((doc) => {
                    const docId = doc.document_id || doc.filename;
                    const docType = (doc.doc_type || "pdf").toUpperCase();
                    return (
                      <tr key={docId}>
                        <td className="doc-name-cell">
                          <span className="table-doc-title" title={doc.name || doc.filename}>
                            {doc.name || doc.filename}
                          </span>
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
                          <span className={`status-pill status-${doc.status}`}>
                            {doc.status}
                          </span>
                        </td>
                        <td className="table-time-cell">{formatDate(doc.created_at)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Right Column: Knowledge Base Distribution & Activity Feed */}
        <div className="dashboard-sidebar-column">
          {/* Format Breakdown Card */}
          <div className="content-card">
            <h3 className="card-heading">Document Formats</h3>
            <p className="card-subtext">Multi-format ingestion distribution</p>

            <div className="format-distribution-list">
              <div className="format-item">
                <span className="format-label">
                  <span className="format-bullet bg-red" />
                  PDF Documents
                </span>
                <span className="format-count">{pdfCount}</span>
              </div>
              <div className="format-item">
                <span className="format-label">
                  <span className="format-bullet bg-blue" />
                  Word (DOCX)
                </span>
                <span className="format-count">{docxCount}</span>
              </div>
              <div className="format-item">
                <span className="format-label">
                  <span className="format-bullet bg-green" />
                  Excel (XLSX)
                </span>
                <span className="format-count">{xlsxCount}</span>
              </div>
              <div className="format-item">
                <span className="format-label">
                  <span className="format-bullet bg-gray" />
                  Plain Text (TXT)
                </span>
                <span className="format-count">{txtCount}</span>
              </div>
            </div>
          </div>

          {/* Recent Queries / Activity Feed */}
          <div className="content-card mt-4">
            <div className="card-header-row">
              <h3 className="card-heading">Recent Activity</h3>
              <span className="badge-count">{recentQueries.length} events</span>
            </div>
            <p className="card-subtext">Session AI reasoning and query traces</p>

            {recentQueries.length === 0 ? (
              <div className="dashboard-empty-mini">
                <ClockIcon size={20} className="empty-mini-icon" />
                <span>No queries executed in current session yet.</span>
              </div>
            ) : (
              <div className="activity-timeline-mini">
                {recentQueries.slice(0, 4).map((q, idx) => (
                  <div key={idx} className="timeline-mini-item">
                    <div className="timeline-dot" />
                    <div className="timeline-mini-content">
                      <div className="timeline-mini-question" title={q.question}>
                        "{q.question}"
                      </div>
                      <div className="timeline-mini-meta">
                        <span className={`pill-mini pill-${q.verification_status || "verified"}`}>
                          {q.verification_status || "completed"}
                        </span>
                        <span>•</span>
                        <span>{q.workflow === "agentic" ? "LangGraph" : "Standard RAG"}</span>
                        <span>•</span>
                        <span>{q.iterations || 1} iter</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
