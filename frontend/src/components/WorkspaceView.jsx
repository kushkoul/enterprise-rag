import React, { useState } from "react";
import {
  SparklesIcon,
  SearchIcon,
  FileTextIcon,
  CopyIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CpuIcon
} from "./Icons";

export default function WorkspaceView({
  question,
  setQuestion,
  handleAsk,
  handleKeyDown,
  loading,
  queryError,
  answer,
  sources,
  workflowMode,
  setWorkflowMode,
  selectedDocIds,
  handleToggleDocSelect,
  handleSelectAllDocs,
  handleClearDocSelection,
  activeDocuments,
  queryResultMeta,
  renderFormattedAnswer,
  isSourceCited
}) {
  const [copied, setCopied] = useState(false);
  const [traceViewerOpen, setTraceViewerOpen] = useState(true);
  const [expandedTraceSteps, setExpandedTraceSteps] = useState({});

  const handleCopyAnswer = () => {
    if (!answer) return;
    navigator.clipboard.writeText(answer);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const toggleTraceStep = (stepIdx) => {
    setExpandedTraceSteps((prev) => ({
      ...prev,
      [stepIdx]: !prev[stepIdx],
    }));
  };

  return (
    <div className="workspace-container">
      {/* Workspace Header & Workflow Configuration */}
      <div className="workspace-header-card">
        <div className="workspace-header-top">
          <div className="workspace-header-info">
            <div className="workspace-title-row">
              <SparklesIcon size={20} className="text-primary-blue" />
              <h2>Document Intelligence Workspace</h2>
            </div>
            <p className="workspace-subtitle">
              Ask natural language questions strictly grounded in authorized corporate documents with mathematical citation provenance.
            </p>
          </div>

          {/* Workflow Toggle */}
          <div className="workflow-selector-wrapper">
            <span className="control-label-sm">Workflow Engine:</span>
            <div className="workflow-toggle-group">
              <button
                type="button"
                className={`workflow-btn ${workflowMode === "agentic" ? "active" : ""}`}
                onClick={() => setWorkflowMode("agentic")}
                title="7-Node Cyclical LangGraph State Machine with Query Rewriting and Grounding Verification"
              >
                <span className="workflow-dot" />
                LangGraph Agentic RAG
              </button>
              <button
                type="button"
                className={`workflow-btn ${workflowMode === "standard" ? "active" : ""}`}
                onClick={() => setWorkflowMode("standard")}
                title="Single-Pass Reciprocal Rank Fusion Hybrid Retrieval"
              >
                Standard Hybrid RAG
              </button>
            </div>
          </div>
        </div>

        {/* Multi-Document Filter Bar */}
        <div className="workspace-doc-filter-section">
          <div className="doc-filter-header-row">
            <div className="doc-filter-status">
              <span className="control-label-sm">Scope Documents:</span>
              <span className="doc-selection-text">
                {selectedDocIds.length === 0
                  ? `Searching across all ${activeDocuments.length} tenant documents`
                  : `Filtering ${selectedDocIds.length} of ${activeDocuments.length} selected document(s)`}
              </span>
            </div>

            <div className="doc-filter-actions">
              <button
                type="button"
                className="selector-text-btn"
                onClick={handleClearDocSelection}
                disabled={selectedDocIds.length === 0}
              >
                Search All
              </button>
              <span className="divider-dot">•</span>
              <button
                type="button"
                className="selector-text-btn"
                onClick={handleSelectAllDocs}
                disabled={activeDocuments.length === 0 || selectedDocIds.length === activeDocuments.length}
              >
                Select All
              </button>
            </div>
          </div>

          {/* Document Filter Chips Grid */}
          {activeDocuments.length > 0 ? (
            <div className="doc-chips-scroll">
              {activeDocuments.map((doc) => {
                const isSelected = selectedDocIds.includes(doc.document_id);
                const docType = (doc.doc_type || "pdf").toUpperCase();
                return (
                  <div
                    key={doc.document_id}
                    className={`doc-filter-chip ${isSelected ? "selected" : ""}`}
                    onClick={() => handleToggleDocSelect(doc.document_id)}
                    title={`Click to ${isSelected ? "deselect" : "filter by"} ${doc.name || doc.filename}`}
                  >
                    <input
                      type="checkbox"
                      checked={isSelected}
                      onChange={() => {}}
                      className="chip-checkbox"
                    />
                    <FileTextIcon size={14} className="chip-file-icon" />
                    <span className="chip-name">{doc.name || doc.filename}</span>
                    <span className="chip-tag chip-tag-version">v{doc.version || 1}</span>
                    <span className={`chip-tag chip-tag-${docType.toLowerCase()}`}>{docType}</span>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="empty-chips-notice">
              No active documents found in this tenant. Upload documents in the Document Library to begin.
            </div>
          )}
        </div>
      </div>

      {/* Query Composer Box */}
      <div className="query-composer-card">
        <div className="composer-textarea-wrapper">
          <textarea
            className="composer-textarea"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question about internal policies, specifications, runbooks, or budgets (e.g., 'What are the rules for carrying over unused vacation days?')..."
            rows={3}
            disabled={loading}
          />
        </div>

        <div className="composer-footer-row">
          <div className="composer-hints">
            <span className="shortcut-hint">
              Press <kbd>Enter</kbd> to query • <kbd>Shift</kbd> + <kbd>Enter</kbd> for new line
            </span>
          </div>

          <div className="composer-actions">
            <button
              type="button"
              className="query-submit-btn"
              onClick={handleAsk}
              disabled={loading || !question.trim()}
            >
              {loading ? (
                <>
                  <span className="spinner-icon" aria-hidden="true" />
                  <span>Reasoning & Searching...</span>
                </>
              ) : (
                <>
                  <SparklesIcon size={16} />
                  <span>Query Knowledge Base</span>
                </>
              )}
            </button>
          </div>
        </div>

        {queryError && (
          <div className="query-error-banner">
            <AlertCircleIcon size={18} className="error-icon" />
            <div className="error-text">{queryError}</div>
          </div>
        )}
      </div>

      {/* Answer & Results Section */}
      {answer && (
        <div className="answer-section-card">
          <div className="answer-card-header">
            <div className="answer-header-left">
              <CheckCircleIcon size={20} className="text-green" />
              <h3>Synthesized Grounded Answer</h3>
              <span className="grounded-badge">Grounded in Evidence</span>
            </div>
            <button
              type="button"
              className="copy-answer-btn"
              onClick={handleCopyAnswer}
              title="Copy answer to clipboard"
            >
              <CopyIcon size={14} />
              <span>{copied ? "Copied!" : "Copy Answer"}</span>
            </button>
          </div>

          <div className="answer-body-content">
            {renderFormattedAnswer(answer)}
          </div>
        </div>
      )}

      {/* LangGraph Agentic Trace Viewer */}
      {queryResultMeta?.trace_events?.length > 0 && queryResultMeta?.workflow === "agentic" && (
        <div className="trace-accordion-card">
          <div
            className="trace-accordion-header"
            onClick={() => setTraceViewerOpen(!traceViewerOpen)}
          >
            <div className="trace-header-title">
              <CpuIcon size={18} className="text-indigo" />
              <h4>LangGraph Agentic Execution Trace</h4>
              <span className={`trace-status-badge status-${queryResultMeta.verification_status}`}>
                {queryResultMeta.verification_status}
              </span>
              <span className="trace-meta-pill">
                Category: <strong>{queryResultMeta.query_category}</strong>
              </span>
              <span className="trace-meta-pill">
                Iterations: <strong>{queryResultMeta.iterations}</strong>
              </span>
            </div>
            <div className="trace-header-toggle">
              <span>{traceViewerOpen ? "Collapse Trace" : "Expand Trace"}</span>
              {traceViewerOpen ? <ChevronDownIcon size={16} /> : <ChevronRightIcon size={16} />}
            </div>
          </div>

          {traceViewerOpen && (
            <div className="trace-timeline-body">
              {queryResultMeta.trace_events.map((ev, idx) => {
                const isExpanded = expandedTraceSteps[idx];
                const hasDetails = ev.details && Object.keys(ev.details).length > 0;
                return (
                  <div key={idx} className={`trace-step-row step-${ev.status}`}>
                    <div className="step-sequence-col">
                      <div className="step-number-circle">{idx + 1}</div>
                      {idx < queryResultMeta.trace_events.length - 1 && <div className="step-connector-line" />}
                    </div>

                    <div className="step-content-card">
                      <div className="step-content-top">
                        <div className="step-title-group">
                          <span className="step-title-text">{ev.title}</span>
                          <span className={`step-badge-status badge-${ev.status}`}>{ev.status}</span>
                        </div>
                        <div className="step-metrics-group">
                          {ev.duration_ms !== undefined && (
                            <span className="step-duration-text">{ev.duration_ms.toFixed(1)} ms</span>
                          )}
                          {hasDetails && (
                            <button
                              type="button"
                              className="step-details-btn"
                              onClick={(e) => {
                                e.stopPropagation();
                                toggleTraceStep(idx);
                              }}
                            >
                              {isExpanded ? "Hide Details" : "Inspect Payload"}
                            </button>
                          )}
                        </div>
                      </div>

                      {isExpanded && hasDetails && (
                        <div className="step-details-json-view">
                          {Object.entries(ev.details).map(([k, v]) => (
                            <div key={k} className="json-field-row">
                              <span className="json-field-key">{k}:</span>
                              <span className="json-field-val">
                                {typeof v === "object" ? JSON.stringify(v, null, 2) : String(v)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Retrieved References Section */}
      {sources.length > 0 && (
        <div className="sources-section-card">
          <div className="sources-card-header">
            <h3>Retrieved Reference Passages ({sources.length})</h3>
            <span className="sources-subtitle">
              Passages retrieved via hybrid search used to formulate the verified response
            </span>
          </div>

          <div className="sources-cards-grid">
            {sources.map((src, index) => {
              const cited = isSourceCited(src, answer);
              const docName = src.source || src.metadata?.source || src.document || "Document";
              const location = src.location || (src.page_number ? `Page ${src.page_number}` : "Full Document");
              const docType = (src.doc_type || "pdf").toUpperCase();

              return (
                <div
                  key={index}
                  className={`source-passage-card ${cited ? "source-cited" : ""}`}
                >
                  <div className="passage-card-top">
                    <div className="passage-doc-info">
                      <FileTextIcon size={16} className={cited ? "text-primary-blue" : "text-gray"} />
                      <span className="passage-doc-name" title={docName}>{docName}</span>
                    </div>
                    {cited && <span className="citation-pill">Cited in Answer</span>}
                  </div>

                  <div className="passage-card-meta">
                    <span className="location-tag">{location}</span>
                    <span className="type-tag">{docType}</span>
                    {src.score !== undefined && (
                      <span className="score-tag">RRF Score: {typeof src.score === "number" ? src.score.toFixed(3) : src.score}</span>
                    )}
                  </div>

                  {src.text && (
                    <div className="passage-snippet-text">
                      "{src.text.length > 240 ? `${src.text.slice(0, 240)}...` : src.text}"
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
