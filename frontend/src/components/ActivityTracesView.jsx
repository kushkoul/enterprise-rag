import React, { useState } from "react";
import {
  ActivityIcon,
  CpuIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  ClockIcon,
  ChevronRightIcon,
  ChevronDownIcon,
  FileTextIcon
} from "./Icons";

export default function ActivityTracesView({
  recentQueries = [],
  activeTrace,
  setActiveTrace,
  formatDate
}) {
  const [selectedTraceIdx, setSelectedTraceIdx] = useState(0);
  const [expandedSteps, setExpandedSteps] = useState({});

  const toggleStep = (stepIdx) => {
    setExpandedSteps((prev) => ({
      ...prev,
      [stepIdx]: !prev[stepIdx],
    }));
  };

  const currentTrace = recentQueries[selectedTraceIdx] || activeTrace;

  return (
    <div className="traces-container">
      {/* View Header */}
      <div className="traces-header-card">
        <div className="traces-header-info">
          <div className="traces-title-row">
            <ActivityIcon size={20} className="text-primary-blue" />
            <h2>Agentic Execution Traces & Workflow Activity</h2>
          </div>
          <p className="traces-subtitle">
            Inspect the step-by-step state machine cycles of the LangGraph agentic reasoning engine, including query classification, iterative retrieval, evidence grading, and citation verification.
          </p>
        </div>
      </div>

      {recentQueries.length === 0 ? (
        <div className="traces-empty-card">
          <CpuIcon size={40} className="empty-traces-icon" />
          <h3>No Execution Traces in Current Session</h3>
          <p>
            Submit an inquiry in the <strong>AI Workspace</strong> using the LangGraph Agentic workflow to generate real-time execution telemetry and event traces.
          </p>
        </div>
      ) : (
        <div className="traces-two-col-layout">
          {/* Left Column: Recent Queries Stream */}
          <div className="traces-history-sidebar">
            <h3 className="sidebar-heading">Session Query Telemetry ({recentQueries.length})</h3>

            <div className="traces-query-list">
              {recentQueries.map((item, idx) => {
                const isSelected = idx === selectedTraceIdx;
                const status = item.verification_status || "completed";
                const totalDuration = (item.trace_events || []).reduce(
                  (acc, s) => acc + (s.duration_ms || 0),
                  0
                );

                return (
                  <div
                    key={idx}
                    className={`trace-query-card ${isSelected ? "selected" : ""}`}
                    onClick={() => setSelectedTraceIdx(idx)}
                  >
                    <div className="trace-query-top">
                      <span className={`pill-mini pill-${status}`}>{status}</span>
                      <span className="trace-workflow-label">
                        {item.workflow === "agentic" ? "LangGraph" : "Standard RAG"}
                      </span>
                    </div>

                    <div className="trace-query-text" title={item.question}>
                      "{item.question}"
                    </div>

                    <div className="trace-query-footer">
                      <span className="trace-meta-item">
                        <ClockIcon size={12} />
                        {totalDuration > 0 ? `${totalDuration.toFixed(1)} ms` : "Instant"}
                      </span>
                      <span className="trace-meta-item">
                        {item.iterations || 1} iter
                      </span>
                      <span className="trace-meta-item">
                        {item.trace_events?.length || 0} nodes
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right Column: Detailed Trace State Machine View */}
          <div className="traces-detail-panel">
            {currentTrace ? (
              <div className="trace-detail-card">
                {/* Trace Meta Header */}
                <div className="trace-detail-header">
                  <div className="detail-header-top">
                    <span className="detail-query-label">Executed Query:</span>
                    <span className={`trace-status-badge status-${currentTrace.verification_status || "verified"}`}>
                      {currentTrace.verification_status || "verified"}
                    </span>
                  </div>
                  <h3 className="detail-query-question">"{currentTrace.question}"</h3>

                  <div className="detail-meta-pills">
                    <span className="meta-pill">
                      Workflow: <strong>{currentTrace.workflow || "agentic"}</strong>
                    </span>
                    <span className="meta-pill">
                      Intent Category: <strong>{currentTrace.query_category || "document_qa"}</strong>
                    </span>
                    <span className="meta-pill">
                      State Iterations: <strong>{currentTrace.iterations ?? 1}</strong>
                    </span>
                  </div>
                </div>

                {/* Step Timeline */}
                <div className="trace-steps-container">
                  <h4 className="timeline-title">State Graph Execution Timeline</h4>

                  {(!currentTrace.trace_events || currentTrace.trace_events.length === 0) ? (
                    <div className="no-events-notice">
                      No discrete trace events recorded for this execution.
                    </div>
                  ) : (
                    <div className="trace-timeline-list">
                      {currentTrace.trace_events.map((ev, sIdx) => {
                        const isExpanded = expandedSteps[sIdx];
                        const hasDetails = ev.details && Object.keys(ev.details).length > 0;

                        return (
                          <div key={sIdx} className={`trace-node-item node-${ev.status}`}>
                            <div className="node-marker-col">
                              <div className="node-marker-circle">{sIdx + 1}</div>
                              {sIdx < currentTrace.trace_events.length - 1 && (
                                <div className="node-marker-line" />
                              )}
                            </div>

                            <div className="node-card-body">
                              <div className="node-card-top">
                                <div className="node-title-group">
                                  <span className="node-title-text">{ev.title}</span>
                                  <span className={`node-badge badge-${ev.status}`}>{ev.status}</span>
                                </div>
                                <div className="node-timing-group">
                                  {ev.duration_ms !== undefined && (
                                    <span className="node-duration-val">
                                      {ev.duration_ms.toFixed(1)} ms
                                    </span>
                                  )}
                                  {hasDetails && (
                                    <button
                                      type="button"
                                      className="node-toggle-btn"
                                      onClick={() => toggleStep(sIdx)}
                                    >
                                      {isExpanded ? "Hide Details" : "Inspect Payload"}
                                    </button>
                                  )}
                                </div>
                              </div>

                              {isExpanded && hasDetails && (
                                <div className="node-json-viewer">
                                  {Object.entries(ev.details).map(([key, val]) => (
                                    <div key={key} className="json-line">
                                      <span className="json-k">{key}:</span>
                                      <span className="json-v">
                                        {typeof val === "object" ? JSON.stringify(val, null, 2) : String(val)}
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
              </div>
            ) : (
              <div className="no-trace-selected">Select a query trace on the left to inspect details.</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
