import React, { useState, useEffect, useCallback, useRef } from "react";
import Sidebar from "./components/Sidebar";
import TopBar from "./components/TopBar";
import DashboardView from "./components/DashboardView";
import WorkspaceView from "./components/WorkspaceView";
import DocumentLibraryView from "./components/DocumentLibraryView";
import ActivityTracesView from "./components/ActivityTracesView";
import AdminView from "./components/AdminView";
import LoginView from "./components/LoginView";
import "./App.css";

const rawApiBaseUrl = import.meta.env.VITE_API_BASE_URL;
const API_BASE_URL =
  rawApiBaseUrl !== undefined
    ? rawApiBaseUrl.replace(/\/+$/, "")
    : "http://127.0.0.1:8000";

const formatFileSize = (bytes) => {
  if (bytes === null || bytes === undefined || isNaN(bytes)) {
    return "Unknown size";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
};

const formatDate = (isoString) => {
  if (!isoString) return "N/A";
  try {
    const d = new Date(isoString);
    return d.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return isoString;
  }
};

const CITATION_REGEX = /(\[[^\]]+,\s*[^\]]+\])/g;

const isSourceCited = (source, answerText) => {
  if (!answerText) return false;
  const sourceName =
    source.source ||
    source.metadata?.source ||
    source.document ||
    "";
  if (!sourceName) return false;
  return answerText.includes(sourceName);
};

export default function App() {
  // Navigation & Shell State
  const [activeTab, setActiveTab] = useState("workspace");
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);

  // Authentication State
  const [token, setToken] = useState(() => sessionStorage.getItem("auth_token") || "");
  const [currentUser, setCurrentUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(true);
  const [loginEmail, setLoginEmail] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginError, setLoginError] = useState("");
  const [loginLoading, setLoginLoading] = useState(false);

  // Document Management State
  const [documents, setDocuments] = useState([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState("");
  const [showDeleted, setShowDeleted] = useState(false);
  const [deletingDoc, setDeletingDoc] = useState(null);
  const [restoringDoc, setRestoringDoc] = useState(null);
  const [docActionStatus, setDocActionStatus] = useState("");

  // Upload State
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState(null);
  const [targetUploadDoc, setTargetUploadDoc] = useState(null);

  // Version Management State
  const [expandedVersions, setExpandedVersions] = useState({});
  const [versionHistories, setVersionHistories] = useState({});
  const [loadingVersions, setLoadingVersions] = useState({});

  // Query & Workspace State
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState([]);
  const [queryError, setQueryError] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [workflowMode, setWorkflowMode] = useState("agentic");
  const [queryResultMeta, setQueryResultMeta] = useState(null);

  // Activity & Traces History (Session-level trace queue)
  const [recentQueries, setRecentQueries] = useState([]);

  // Admin User Management State
  const [tenantUsers, setTenantUsers] = useState([]);
  const [usersLoading, setUsersLoading] = useState(false);
  const [newEmail, setNewEmail] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [newRole, setNewRole] = useState("viewer");
  const [userActionMsg, setUserActionMsg] = useState("");

  // System Health
  const [healthStatus, setHealthStatus] = useState("healthy");

  // Authenticated Fetch Callback
  const authFetch = useCallback(
    async (url, options = {}) => {
      const headers = {
        "X-Requested-With": "XMLHttpRequest",
        ...(options.headers || {}),
      };
      if (token) {
        headers["Authorization"] = `Bearer ${token}`;
      }
      const response = await fetch(url, {
        ...options,
        headers,
        credentials: "include",
      });

      if (response.status === 401) {
        setCurrentUser(null);
        setToken("");
        sessionStorage.removeItem("auth_token");
      }
      return response;
    },
    [token]
  );

  // Check session on load
  useEffect(() => {
    const checkAuth = async () => {
      try {
        const res = await authFetch(`${API_BASE_URL}/auth/me`);
        if (res.ok) {
          const user = await res.json();
          setCurrentUser(user);
        } else {
          setCurrentUser(null);
        }
      } catch (err) {
        console.warn("Auth check error:", err);
        setCurrentUser(null);
      } finally {
        setAuthChecking(false);
      }
    };
    checkAuth();
  }, [authFetch]);

  // Periodic health check
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/health`);
        if (res.ok) {
          const data = await res.json();
          setHealthStatus(data.status || "healthy");
        } else {
          setHealthStatus("degraded");
        }
      } catch {
        setHealthStatus("degraded");
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  // Fetch Documents
  const fetchDocuments = useCallback(
    async (includeDeleted = showDeleted) => {
      if (!currentUser) return;
      setDocsLoading(true);
      setDocsError("");

      try {
        const url = `${API_BASE_URL}/documents?include_deleted=${includeDeleted}`;
        const response = await authFetch(url);
        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            typeof data.detail === "string"
              ? data.detail
              : data.detail?.message || "Failed to fetch documents."
          );
        }

        setDocuments(Array.isArray(data.documents) ? data.documents : []);
      } catch (error) {
        console.error("Fetch documents error:", error);
        setDocsError(error.message || "Failed to load documents.");
      } finally {
        setDocsLoading(false);
      }
    },
    [currentUser, showDeleted, authFetch]
  );

  useEffect(() => {
    if (currentUser) {
      fetchDocuments(showDeleted);
    }
  }, [currentUser, fetchDocuments, showDeleted]);

  // Fetch Tenant Users (for Admin)
  const fetchTenantUsers = useCallback(async () => {
    if (!currentUser || currentUser.role !== "admin") return;
    setUsersLoading(true);
    try {
      const res = await authFetch(`${API_BASE_URL}/users`);
      if (res.ok) {
        const data = await res.json();
        setTenantUsers(data.users || []);
      }
    } catch (err) {
      console.error("Fetch users error:", err);
    } finally {
      setUsersLoading(false);
    }
  }, [currentUser, authFetch]);

  useEffect(() => {
    if (activeTab === "admin" && currentUser?.role === "admin") {
      fetchTenantUsers();
    }
  }, [activeTab, currentUser, fetchTenantUsers]);

  // Login Handler
  const handleLogin = async (e) => {
    e?.preventDefault();
    if (!loginEmail.trim() || !loginPassword) {
      setLoginError("Please enter your email and password.");
      return;
    }
    setLoginLoading(true);
    setLoginError("");

    try {
      const res = await fetch(`${API_BASE_URL}/auth/login`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Requested-With": "XMLHttpRequest",
        },
        credentials: "include",
        body: JSON.stringify({ email: loginEmail.trim(), password: loginPassword }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Authentication failed.");
      }
      setToken(data.access_token);
      sessionStorage.setItem("auth_token", data.access_token);
      setCurrentUser(data.user);
      setLoginPassword("");
      setActiveTab("dashboard");
    } catch (err) {
      setLoginError(err.message || "Failed to sign in.");
    } finally {
      setLoginLoading(false);
    }
  };

  // Logout Handler
  const handleLogout = async () => {
    try {
      await fetch(`${API_BASE_URL}/auth/logout`, {
        method: "POST",
        headers: { "X-Requested-With": "XMLHttpRequest" },
        credentials: "include",
      });
    } catch {
      // Ignore network errors on logout
    }
    setCurrentUser(null);
    setToken("");
    sessionStorage.removeItem("auth_token");
    setDocuments([]);
    setAnswer("");
    setSources([]);
    setRecentQueries([]);
  };

  // Document Upload Handler
  const handleUpload = async () => {
    if (!file) {
      setUploadFeedback({
        type: "error",
        message: "Please select a file first (.pdf, .docx, .xlsx, or .txt).",
      });
      return;
    }

    const formData = new FormData();
    formData.append("file", file);
    if (targetUploadDoc) {
      formData.append("document_id", targetUploadDoc.document_id);
    }

    setUploading(true);
    setUploadFeedback(null);

    try {
      const response = await authFetch(`${API_BASE_URL}/documents/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Upload failed."
        );
      }

      const isDup = Boolean(data.is_duplicate);
      setUploadFeedback({
        type: "success",
        filename: data.filename || file.name,
        documentId: data.document_id,
        version: data.version,
        isDuplicate: isDup,
        pagesProcessed: data.pages_processed ?? null,
        chunksCreated: data.chunks_created ?? null,
        message: isDup
          ? "Exact duplicate detected: identical content is already indexed (idempotent)."
          : targetUploadDoc
          ? `Successfully indexed revision as Version ${data.version} for document.`
          : "Document successfully processed, embedded, and indexed into the vector database.",
      });

      setFile(null);
      setTargetUploadDoc(null);

      if (data.document_id) {
        setVersionHistories((prev) => {
          const next = { ...prev };
          delete next[data.document_id];
          return next;
        });
      }

      await fetchDocuments();
    } catch (error) {
      console.error("Upload error:", error);
      setUploadFeedback({
        type: "error",
        filename: file?.name,
        message: error.message || "Failed to upload document.",
      });
    } finally {
      setUploading(false);
    }
  };

  // Soft Delete Handler
  const handleDelete = async (doc) => {
    const identifier = doc.document_id || doc.filename;
    if (!identifier || deletingDoc) return;

    setDeletingDoc(identifier);
    setDocActionStatus("");

    try {
      const response = await authFetch(
        `${API_BASE_URL}/documents/${encodeURIComponent(identifier)}`,
        { method: "DELETE" }
      );
      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Failed to delete document."
        );
      }

      setDocActionStatus(data.message || "Document soft-deleted successfully.");
      await fetchDocuments();
    } catch (error) {
      console.error("Delete document error:", error);
      setDocActionStatus(`Delete failed: ${error.message}`);
    } finally {
      setDeletingDoc(null);
    }
  };

  // Restore Handler
  const handleRestore = async (doc) => {
    const docId = doc.document_id || doc.filename;
    if (!docId || restoringDoc) return;

    setRestoringDoc(docId);
    setDocActionStatus("");

    try {
      const response = await authFetch(
        `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/restore`,
        { method: "POST" }
      );
      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Failed to restore document."
        );
      }

      setDocActionStatus(data.message || "Document restored successfully.");
      await fetchDocuments();
    } catch (error) {
      console.error("Restore document error:", error);
      setDocActionStatus(`Restore failed: ${error.message}`);
    } finally {
      setRestoringDoc(null);
    }
  };

  // Version History Toggle & Fetch
  const toggleVersionHistory = async (docId) => {
    const isExpanded = Boolean(expandedVersions[docId]);
    setExpandedVersions((prev) => ({
      ...prev,
      [docId]: !isExpanded,
    }));

    if (!isExpanded && !versionHistories[docId]) {
      setLoadingVersions((prev) => ({ ...prev, [docId]: true }));
      try {
        const response = await authFetch(
          `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/versions`
        );
        const data = await response.json();
        if (response.ok && Array.isArray(data.versions)) {
          setVersionHistories((prev) => ({
            ...prev,
            [docId]: data.versions,
          }));
        }
      } catch (err) {
        console.error("Error fetching version history:", err);
      } finally {
        setLoadingVersions((prev) => ({ ...prev, [docId]: false }));
      }
    }
  };

  // Query Execution Handler
  const handleAsk = async () => {
    if (!question.trim()) {
      setQueryError("Please enter a question to query the knowledge base.");
      return;
    }

    setLoading(true);
    setQueryError("");
    setAnswer("");
    setSources([]);
    setQueryResultMeta(null);

    const payload = {
      question: question.trim(),
      workflow: workflowMode,
    };
    if (selectedDocIds.length > 0) {
      payload.document_ids = selectedDocIds;
    }

    try {
      const response = await authFetch(`${API_BASE_URL}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Something went wrong while querying."
        );
      }

      const meta = {
        question: question.trim(),
        workflow: data.workflow || workflowMode,
        iterations: data.iterations ?? 0,
        query_category: data.query_category || "document_qa",
        verification_status: data.verification_status || "unknown",
        trace_events: data.trace_events || [],
        rewrites: data.rewrites || [],
        timestamp: new Date().toISOString(),
      };

      setAnswer(data.answer || "No answer returned.");
      setSources(data.sources || data.retrieved_chunks || []);
      setQueryResultMeta(meta);

      // Append to session query history
      setRecentQueries((prev) => [meta, ...prev]);
    } catch (error) {
      console.error("Query error:", error);
      setQueryError(error.message || "Failed to process query.");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleAsk();
    }
  };

  // Multi-Document Selection Helpers
  const activeDocuments = documents.filter((d) => d.status !== "soft_deleted");

  const handleToggleDocSelect = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleSelectAllDocs = () => {
    setSelectedDocIds(activeDocuments.map((d) => d.document_id));
  };

  const handleClearDocSelection = () => {
    setSelectedDocIds([]);
  };

  // Admin User Creation Handler
  const handleCreateUser = async (e) => {
    e.preventDefault();
    if (!newEmail.trim() || !newPassword) return;
    setUserActionMsg("");
    try {
      const res = await authFetch(`${API_BASE_URL}/users`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: newEmail.trim(), password: newPassword, role: newRole }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to create user.");
      }
      setUserActionMsg(`User "${data.email}" provisioned successfully.`);
      setNewEmail("");
      setNewPassword("");
      await fetchTenantUsers();
    } catch (err) {
      setUserActionMsg(`Error: ${err.message}`);
    }
  };

  // Formatted Answer Renderer with Inline Citations
  const renderFormattedAnswer = (text) => {
    if (!text) return null;
    const paragraphs = text.split(/\n\s*\n/).filter(Boolean);

    return paragraphs.map((para, pIdx) => {
      const parts = para.split(CITATION_REGEX);
      return (
        <p key={pIdx} className="answer-text-para">
          {parts.map((part, idx) => {
            if (/^\[[^\]]+,\s*[^\]]+\]$/.test(part)) {
              return (
                <span
                  key={idx}
                  className="citation-token"
                  title="Verified document citation"
                >
                  {part}
                </span>
              );
            }
            return part;
          })}
        </p>
      );
    });
  };

  // Auth Checking Loading Screen
  if (authChecking) {
    return (
      <div className="app-loading-screen">
        <div className="loading-card-center">
          <div className="spinner-large" />
          <h2 className="loading-title">Enterprise Document Intelligence</h2>
          <p className="loading-sub">Verifying secure tenant session...</p>
        </div>
      </div>
    );
  }

  // Unauthenticated Login Screen
  if (!currentUser) {
    return (
      <LoginView
        loginEmail={loginEmail}
        setLoginEmail={setLoginEmail}
        loginPassword={loginPassword}
        setLoginPassword={setLoginPassword}
        loginError={loginError}
        loginLoading={loginLoading}
        handleLogin={handleLogin}
      />
    );
  }

  return (
    <div className="app-shell-layout">
      {/* Collapsible Left Sidebar */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        isCollapsed={isSidebarCollapsed}
        setIsCollapsed={setIsSidebarCollapsed}
        currentUser={currentUser}
        documentsCount={documents.length}
        traceCount={recentQueries.length}
      />

      {/* Main Content Area */}
      <div className={`app-main-viewport ${isSidebarCollapsed ? "sidebar-collapsed" : ""}`}>
        {/* Modern Top Navigation Bar */}
        <TopBar
          activeTab={activeTab}
          currentUser={currentUser}
          handleLogout={handleLogout}
          isSidebarOpen={isMobileSidebarOpen}
          setIsSidebarOpen={setIsMobileSidebarOpen}
        />

        {/* Dynamic Route View */}
        <main className="app-page-content">
          {activeTab === "dashboard" && (
            <DashboardView
              documents={documents}
              activeDocuments={activeDocuments}
              currentUser={currentUser}
              setActiveTab={setActiveTab}
              recentQueries={recentQueries}
              healthStatus={healthStatus}
              formatFileSize={formatFileSize}
              formatDate={formatDate}
            />
          )}

          {activeTab === "workspace" && (
            <WorkspaceView
              question={question}
              setQuestion={setQuestion}
              handleAsk={handleAsk}
              handleKeyDown={handleKeyDown}
              loading={loading}
              queryError={queryError}
              answer={answer}
              sources={sources}
              workflowMode={workflowMode}
              setWorkflowMode={setWorkflowMode}
              selectedDocIds={selectedDocIds}
              handleToggleDocSelect={handleToggleDocSelect}
              handleSelectAllDocs={handleSelectAllDocs}
              handleClearDocSelection={handleClearDocSelection}
              activeDocuments={activeDocuments}
              queryResultMeta={queryResultMeta}
              renderFormattedAnswer={renderFormattedAnswer}
              isSourceCited={isSourceCited}
            />
          )}

          {activeTab === "library" && (
            <DocumentLibraryView
              documents={documents}
              docsLoading={docsLoading}
              docsError={docsError}
              currentUser={currentUser}
              file={file}
              setFile={setFile}
              uploading={uploading}
              uploadFeedback={uploadFeedback}
              setUploadFeedback={setUploadFeedback}
              handleUpload={handleUpload}
              targetUploadDoc={targetUploadDoc}
              setTargetUploadDoc={setTargetUploadDoc}
              handleDelete={handleDelete}
              handleRestore={handleRestore}
              deletingDoc={deletingDoc}
              restoringDoc={restoringDoc}
              docActionStatus={docActionStatus}
              showDeleted={showDeleted}
              setShowDeleted={setShowDeleted}
              expandedVersions={expandedVersions}
              versionHistories={versionHistories}
              loadingVersions={loadingVersions}
              toggleVersionHistory={toggleVersionHistory}
              formatFileSize={formatFileSize}
              formatDate={formatDate}
            />
          )}

          {activeTab === "traces" && (
            <ActivityTracesView
              recentQueries={recentQueries}
              activeTrace={queryResultMeta}
              setActiveTrace={setQueryResultMeta}
              formatDate={formatDate}
            />
          )}

          {activeTab === "admin" && currentUser?.role === "admin" && (
            <AdminView
              currentUser={currentUser}
              tenantUsers={tenantUsers}
              usersLoading={usersLoading}
              newEmail={newEmail}
              setNewEmail={setNewEmail}
              newPassword={newPassword}
              setNewPassword={setNewPassword}
              newRole={newRole}
              setNewRole={setNewRole}
              handleCreateUser={handleCreateUser}
              userActionMsg={userActionMsg}
              setUserActionMsg={setUserActionMsg}
              formatDate={formatDate}
            />
          )}
        </main>
      </div>
    </div>
  );
}
