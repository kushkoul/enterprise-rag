import React from "react";
import { UserIcon, LogOutIcon, MenuIcon } from "./Icons";

export default function TopBar({
  activeTab,
  currentUser,
  handleLogout,
  isSidebarOpen,
  setIsSidebarOpen,
}) {
  const getTabTitle = (tab) => {
    switch (tab) {
      case "dashboard":
        return "Executive Overview & System Metrics";
      case "workspace":
        return "AI Intelligence & Document QA";
      case "library":
        return "Document Management & Version Registry";
      case "traces":
        return "Agentic Execution Traces & Workflow Activity";
      case "admin":
        return "Tenant Administration & Access Control";
      default:
        return "Enterprise Document Intelligence";
    }
  };

  const getTabSubtitle = (tab) => {
    switch (tab) {
      case "dashboard":
        return "Real-time index statistics, system health, and activity telemetry";
      case "workspace":
        return "Grounded reasoning with LangGraph and verifiable citation synthesis";
      case "library":
        return "Multi-format document ingestion, revisions, and soft-deletion";
      case "traces":
        return "Inspect cyclical state-machine decisions, durations, and diagnostics";
      case "admin":
        return "Manage users, permission tiers, and tenant boundaries";
      default:
        return "Enterprise RAG Platform";
    }
  };

  return (
    <header className="app-topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="mobile-sidebar-toggle"
          onClick={() => setIsSidebarOpen(!isSidebarOpen)}
          title="Toggle Navigation"
        >
          <MenuIcon size={18} />
        </button>
        <div className="topbar-title-block">
          <h1 className="topbar-title">{getTabTitle(activeTab)}</h1>
          <span className="topbar-subtitle">{getTabSubtitle(activeTab)}</span>
        </div>
      </div>

      <div className="topbar-right">
        {/* Workspace / Tenant Indicator */}
        <div className="workspace-pill" title={`Active Tenant: ${currentUser?.tenant_id}`}>
          <span className="tenant-icon">🏢</span>
          <span className="tenant-name">{currentUser?.tenant_id || "default"}</span>
        </div>

        {/* User Profile Pill */}
        <div className="user-profile-menu">
          <div className="user-avatar">
            <UserIcon size={16} />
          </div>
          <div className="user-details">
            <span className="user-email-text" title={currentUser?.email}>
              {currentUser?.email}
            </span>
            <span className={`user-role-badge role-${currentUser?.role}`}>
              {currentUser?.role}
            </span>
          </div>
        </div>

        {/* Sign Out Button */}
        <button
          type="button"
          className="sign-out-button"
          onClick={handleLogout}
          title="Sign out of workspace"
        >
          <LogOutIcon size={16} />
          <span className="sign-out-text">Sign Out</span>
        </button>
      </div>
    </header>
  );
}
