import React, { useState } from "react";
import {
  AdminIcon,
  UserIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  XIcon,
  LayersIcon,
  ShieldIcon
} from "./Icons";

export default function AdminView({
  currentUser,
  tenantUsers = [],
  usersLoading,
  newEmail,
  setNewEmail,
  newPassword,
  setNewPassword,
  newRole,
  setNewRole,
  handleCreateUser,
  userActionMsg,
  setUserActionMsg,
  formatDate
}) {
  const [isInviteModalOpen, setIsInviteModalOpen] = useState(false);

  const onSubmitCreate = async (e) => {
    await handleCreateUser(e);
    if (!userActionMsg || !userActionMsg.startsWith("Error")) {
      setIsInviteModalOpen(false);
    }
  };

  return (
    <div className="admin-container">
      {/* Admin Header */}
      <div className="admin-header-card">
        <div className="admin-header-info">
          <div className="admin-title-row">
            <AdminIcon size={20} className="text-primary-blue" />
            <h2>Tenant Administration & Access Control</h2>
          </div>
          <p className="admin-subtitle">
            Manage user identity, role-based authorization tiers, and security constraints for tenant{" "}
            <strong>{currentUser?.tenant_id}</strong>.
          </p>
        </div>

        <div className="admin-header-actions">
          <button
            type="button"
            className="invite-user-btn"
            onClick={() => {
              setUserActionMsg("");
              setIsInviteModalOpen(true);
            }}
          >
            <UserIcon size={16} />
            <span>Provision New User</span>
          </button>
        </div>
      </div>

      {/* Global Action Message */}
      {userActionMsg && (
        <div
          className={`admin-feedback-banner ${
            userActionMsg.startsWith("Error") ? "feedback-error" : "feedback-success"
          }`}
        >
          {userActionMsg.startsWith("Error") ? (
            <AlertCircleIcon size={18} />
          ) : (
            <CheckCircleIcon size={18} />
          )}
          <span>{userActionMsg}</span>
        </div>
      )}

      {/* Role Permission Matrix Card */}
      <div className="role-matrix-card">
        <h3 className="section-title">Tenant Role Permissions Matrix</h3>
        <p className="section-subtext">
          Access control is enforced at both API route decorators and vector store metadata layers.
        </p>

        <div className="roles-grid">
          <div className="role-card role-card-admin">
            <div className="role-card-header">
              <span className="role-pill-badge role-admin">admin</span>
              <span className="role-title">Administrator</span>
            </div>
            <p className="role-desc">Full administrative privileges within the tenant boundary.</p>
            <ul className="role-perm-list">
              <li>✓ User provisioning & role assignment</li>
              <li>✓ Multi-format document upload & indexing</li>
              <li>✓ Document revision superseding</li>
              <li>✓ Soft-deletion & one-click restoration</li>
              <li>✓ Query knowledge base & inspect traces</li>
              <li>✓ View Prometheus system metrics</li>
            </ul>
          </div>

          <div className="role-card role-card-contributor">
            <div className="role-card-header">
              <span className="role-pill-badge role-contributor">contributor</span>
              <span className="role-title">Contributor</span>
            </div>
            <p className="role-desc">Knowledge author and policy manager.</p>
            <ul className="role-perm-list">
              <li>✓ Multi-format document upload & indexing</li>
              <li>✓ Upload document revisions (v2, v3...)</li>
              <li>✓ Soft-delete owned documents</li>
              <li>✓ Restore soft-deleted documents</li>
              <li>✓ Query knowledge base & inspect traces</li>
              <li>✗ Cannot manage users or view metrics</li>
            </ul>
          </div>

          <div className="role-card role-card-viewer">
            <div className="role-card-header">
              <span className="role-pill-badge role-viewer">viewer</span>
              <span className="role-title">Viewer</span>
            </div>
            <p className="role-desc">Consumer of verified knowledge.</p>
            <ul className="role-perm-list">
              <li>✓ Natural language query knowledge base</li>
              <li>✓ Inspect grounded citations & sources</li>
              <li>✓ View document list in read-only mode</li>
              <li>✗ Cannot upload or version documents</li>
              <li>✗ Cannot delete or modify documents</li>
              <li>✗ Cannot provision users</li>
            </ul>
          </div>
        </div>
      </div>

      {/* Tenant Users Table Card */}
      <div className="users-table-card">
        <div className="card-header-row">
          <div>
            <h3 className="section-title">Active Tenant Users ({tenantUsers.length})</h3>
            <p className="section-subtext">Users assigned to tenant <code>{currentUser?.tenant_id}</code></p>
          </div>
        </div>

        {usersLoading ? (
          <div className="table-loading-state">
            <span className="spinner-icon" />
            <span>Loading user accounts...</span>
          </div>
        ) : tenantUsers.length === 0 ? (
          <div className="table-empty-state">
            <UserIcon size={32} className="empty-table-icon" />
            <p>No other users provisioned in this tenant.</p>
          </div>
        ) : (
          <div className="table-responsive">
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th>User Email</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Token Version</th>
                  <th>Account Created</th>
                </tr>
              </thead>
              <tbody>
                {tenantUsers.map((u) => (
                  <tr key={u.id}>
                    <td className="user-email-cell">
                      <div className="user-email-flex">
                        <div className="table-user-avatar">
                          {u.email.charAt(0).toUpperCase()}
                        </div>
                        <span className="user-email-text">{u.email}</span>
                        {u.id === currentUser?.id && (
                          <span className="current-user-tag">You</span>
                        )}
                      </div>
                    </td>
                    <td>
                      <span className={`role-badge role-${u.role}`}>{u.role}</span>
                    </td>
                    <td>
                      <span className={`status-pill status-${u.is_active ? "active" : "disabled"}`}>
                        {u.is_active ? "Active" : "Disabled"}
                      </span>
                    </td>
                    <td>
                      <code className="token-version-tag">v{u.token_version ?? 1}</code>
                    </td>
                    <td className="table-time-cell">{formatDate(u.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Provision User Modal */}
      {isInviteModalOpen && (
        <div className="modal-backdrop" onClick={() => setIsInviteModalOpen(false)}>
          <div className="modal-dialog modal-md" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title-row">
                <UserIcon size={18} className="text-primary-blue" />
                <h3>Provision New Tenant User</h3>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setIsInviteModalOpen(false)}
              >
                <XIcon size={16} />
              </button>
            </div>

            <form onSubmit={onSubmitCreate}>
              <div className="modal-body">
                <p className="modal-body-subtext">
                  Create a new authorized account scoped strictly to tenant <strong>{currentUser?.tenant_id}</strong>.
                </p>

                <div className="modal-form-group">
                  <label className="form-label" htmlFor="new-user-email">
                    Corporate Email Address
                  </label>
                  <input
                    id="new-user-email"
                    type="email"
                    className="modal-input"
                    value={newEmail}
                    onChange={(e) => setNewEmail(e.target.value)}
                    placeholder="colleague@enterprise.local"
                    required
                    autoFocus
                  />
                </div>

                <div className="modal-form-group">
                  <label className="form-label" htmlFor="new-user-password">
                    Temporary Password (minimum 8 characters)
                  </label>
                  <input
                    id="new-user-password"
                    type="password"
                    className="modal-input"
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    placeholder="••••••••••••"
                    required
                    minLength={8}
                  />
                </div>

                <div className="modal-form-group">
                  <label className="form-label" htmlFor="new-user-role">
                    Role & Authorization Level
                  </label>
                  <select
                    id="new-user-role"
                    className="modal-select"
                    value={newRole}
                    onChange={(e) => setNewRole(e.target.value)}
                  >
                    <option value="viewer">Viewer (Read-only query & citation inspection)</option>
                    <option value="contributor">Contributor (Document upload, revision indexing & soft delete)</option>
                    <option value="admin">Administrator (Full tenant control & user provisioning)</option>
                  </select>
                </div>
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => setIsInviteModalOpen(false)}
                >
                  Cancel
                </button>
                <button type="submit" className="primary-action-btn">
                  Create User Account
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
