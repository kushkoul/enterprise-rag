import React from "react";
import {
  DashboardIcon,
  WorkspaceIcon,
  LibraryIcon,
  ActivityIcon,
  AdminIcon,
  ChevronRightIcon,
  SparklesIcon,
  MenuIcon
} from "./Icons";

export default function Sidebar({
  activeTab,
  setActiveTab,
  isCollapsed,
  setIsCollapsed,
  currentUser,
  documentsCount,
  traceCount
}) {
  const isAdmin = currentUser?.role === "admin";

  const navItems = [
    {
      id: "dashboard",
      label: "Dashboard",
      icon: <DashboardIcon size={18} />,
      badge: null,
    },
    {
      id: "workspace",
      label: "AI Workspace",
      icon: <WorkspaceIcon size={18} />,
      badge: "AI",
      badgeClass: "badge-ai",
    },
    {
      id: "library",
      label: "Document Library",
      icon: <LibraryIcon size={18} />,
      badge: documentsCount > 0 ? documentsCount : null,
    },
    {
      id: "traces",
      label: "Activity & Traces",
      icon: <ActivityIcon size={18} />,
      badge: traceCount > 0 ? traceCount : null,
    },
  ];

  if (isAdmin) {
    navItems.push({
      id: "admin",
      label: "Administration",
      icon: <AdminIcon size={18} />,
      badge: "Admin",
      badgeClass: "badge-admin",
    });
  }

  return (
    <aside className={`app-sidebar ${isCollapsed ? "collapsed" : ""}`}>
      {/* Brand Header */}
      <div className="sidebar-brand">
        <div className="brand-icon-wrapper">
          <SparklesIcon size={20} className="brand-svg" />
        </div>
        {!isCollapsed && (
          <div className="brand-text">
            <span className="brand-title">Enterprise RAG</span>
            <span className="brand-sub">Document Intelligence</span>
          </div>
        )}
        <button
          type="button"
          className="sidebar-collapse-btn"
          onClick={() => setIsCollapsed(!isCollapsed)}
          title={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          <MenuIcon size={16} />
        </button>
      </div>

      {/* Navigation Menu */}
      <nav className="sidebar-nav">
        <div className="nav-group-label">{!isCollapsed ? "MAIN NAVIGATION" : "•"}</div>
        <ul className="nav-list">
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <li key={item.id} className="nav-item">
                <button
                  type="button"
                  className={`nav-button ${isActive ? "active" : ""}`}
                  onClick={() => setActiveTab(item.id)}
                  title={isCollapsed ? item.label : undefined}
                >
                  <span className="nav-icon">{item.icon}</span>
                  {!isCollapsed && <span className="nav-label">{item.label}</span>}
                  {!isCollapsed && item.badge && (
                    <span className={`nav-badge ${item.badgeClass || ""}`}>
                      {item.badge}
                    </span>
                  )}
                  {!isCollapsed && isActive && (
                    <ChevronRightIcon size={14} className="nav-active-indicator" />
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      {/* Sidebar Footer / Tenant & System Health */}
      <div className="sidebar-footer">
        <div className="system-health-pill">
          <span className="pulse-dot" />
          {!isCollapsed && <span className="health-label">System Healthy</span>}
        </div>
        {!isCollapsed && currentUser && (
          <div className="tenant-context-info">
            <span className="tenant-tag-label">Tenant ID:</span>
            <code className="tenant-tag-code">{currentUser.tenant_id}</code>
          </div>
        )}
      </div>
    </aside>
  );
}
