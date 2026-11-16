import React from "react";
import { SparklesIcon, ShieldIcon, AlertCircleIcon, UserIcon } from "./Icons";

export default function LoginView({
  loginEmail,
  setLoginEmail,
  loginPassword,
  setLoginPassword,
  loginError,
  loginLoading,
  handleLogin
}) {
  return (
    <div className="login-page-container">
      <div className="login-brand-panel">
        <div className="login-card-surface">
          {/* Brand Header */}
          <div className="login-brand-header">
            <div className="login-brand-icon">
              <SparklesIcon size={24} className="text-primary-blue" />
            </div>
            <h1 className="login-title">Enterprise RAG</h1>
            <p className="login-subtitle">
              Document Intelligence & Agentic Reasoning Platform
            </p>
          </div>

          {/* Error Message */}
          {loginError && (
            <div className="login-error-banner">
              <AlertCircleIcon size={18} className="error-icon" />
              <span>{loginError}</span>
            </div>
          )}

          {/* Form */}
          <form className="login-form-element" onSubmit={handleLogin}>
            <div className="login-field-group">
              <label className="login-label" htmlFor="login-email-input">
                Work Email
              </label>
              <input
                id="login-email-input"
                type="email"
                className="login-text-input"
                value={loginEmail}
                onChange={(e) => setLoginEmail(e.target.value)}
                placeholder="name@enterprise.local"
                required
                autoFocus
              />
            </div>

            <div className="login-field-group">
              <label className="login-label" htmlFor="login-password-input">
                Password
              </label>
              <input
                id="login-password-input"
                type="password"
                className="login-text-input"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                placeholder="••••••••••••"
                required
              />
            </div>

            <button
              type="submit"
              className="login-submit-btn"
              disabled={loginLoading}
            >
              {loginLoading ? (
                <>
                  <span className="spinner-icon" aria-hidden="true" />
                  <span>Verifying Credentials...</span>
                </>
              ) : (
                <span>Sign In to Workspace</span>
              )}
            </button>
          </form>

          <div className="login-security-notice">
            <span>Protected by enterprise authentication and tenant defense isolation.</span>
          </div>
        </div>
      </div>
    </div>
  );
}
