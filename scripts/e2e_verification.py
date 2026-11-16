import json
import urllib.request
import urllib.error
import time
import subprocess
import os
import io

API_BASE = "http://localhost:3000"

def request_json(path, method="GET", data=None, token=None, files=None):
    headers = {"X-Requested-With": "XMLHttpRequest"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    body = None
    if files:
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        buf = io.BytesIO()
        for field, (fname, fcontent, ftype) in files.items():
            buf.write(f"--{boundary}\r\n".encode())
            buf.write(f'Content-Disposition: form-data; name="{field}"; filename="{fname}"\r\n'.encode())
            buf.write(f"Content-Type: {ftype}\r\n\r\n".encode())
            buf.write(fcontent if isinstance(fcontent, bytes) else fcontent.encode())
            buf.write(b"\r\n")
        if data:
            for k, v in data.items():
                buf.write(f"--{boundary}\r\n".encode())
                buf.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
                buf.write(str(v).encode())
                buf.write(b"\r\n")
        buf.write(f"--{boundary}--\r\n".encode())
        body = buf.getvalue()
    elif data is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(data).encode()

    req = urllib.request.Request(f"{API_BASE}{path}", data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            content = resp.read().decode()
            return resp.status, json.loads(content) if content else {}
    except urllib.error.HTTPError as e:
        content = e.read().decode()
        try:
            err_json = json.loads(content)
        except Exception:
            err_json = {"detail": content}
        return e.code, err_json

def get_latest_n8n_execution():
    cmd = [
        "docker", "run", "--rm", "-v", "enterprise_rag_n8n_data:/data",
        "python:3.11-alpine", "python", "-c",
        "import sqlite3, json; conn = sqlite3.connect('/data/database.sqlite'); c = conn.cursor(); c.execute('SELECT id, finished, mode, status, createdAt FROM execution_entity ORDER BY id DESC LIMIT 1'); print(json.dumps(c.fetchone()))"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = res.stdout.strip()
    if out:
        try:
            return json.loads(out)
        except Exception:
            pass
    return None

print("=== STARTING END-TO-END VERIFICATION (VIA FRONTEND REVERSE PROXY) ===")

# 1. Unauthenticated rejection
st, body = request_json("/auth/me")
print(f"1a. Unauthenticated /auth/me -> HTTP {st} (Expected: 401)")
assert st == 401, f"Expected 401, got {st}"

st, body = request_json("/documents")
print(f"1b. Unauthenticated /documents -> HTTP {st} (Expected: 401)")
assert st == 401, f"Expected 401, got {st}"

# 2. Login verification
ADMIN_PWD = os.environ.get("ADMIN_PASSWORD", "AdminSecure2026!")
CONTRIB_PWD = os.environ.get("CONTRIB_PASSWORD", "ContribSecure2026!")
VIEWER_PWD = os.environ.get("VIEWER_PASSWORD", "ViewerSecure2026!")

st, admin_login = request_json("/auth/login", method="POST", data={"email": "admin@enterprise.local", "password": ADMIN_PWD})
assert st == 200, f"Admin login failed: {admin_login}"
admin_token = admin_login["access_token"]
print(f"2a. Admin Login -> HTTP {st}, role={admin_login['user']['role']}")

st, contrib_login = request_json("/auth/login", method="POST", data={"email": "contributor@enterprise.local", "password": CONTRIB_PWD})
assert st == 200, f"Contributor login failed: {contrib_login}"
contrib_token = contrib_login["access_token"]
print(f"2b. Contributor Login -> HTTP {st}, role={contrib_login['user']['role']}")

st, viewer_login = request_json("/auth/login", method="POST", data={"email": "viewer@enterprise.local", "password": VIEWER_PWD})
assert st == 200, f"Viewer login failed: {viewer_login}"
viewer_token = viewer_login["access_token"]
print(f"2c. Viewer Login -> HTTP {st}, role={viewer_login['user']['role']}")

# 3. Admin user management
st, users_list = request_json("/users", token=admin_token)
print(f"3a. Admin /users list -> HTTP {st}, total={users_list.get('total')}")
assert st == 200

st, viewer_users = request_json("/users", token=viewer_token)
print(f"3b. Viewer /users list -> HTTP {st} (Expected: 403 Forbidden)")
assert st == 403, f"Expected 403, got {st}"

# 4. Viewer cannot upload or delete
st, viewer_upload = request_json(
    "/documents/upload",
    method="POST",
    token=viewer_token,
    files={"file": ("viewer_test.txt", "This should be rejected.", "text/plain")}
)
print(f"4a. Viewer upload -> HTTP {st} (Expected: 403 Forbidden)")
assert st == 403, f"Expected 403, got {st}"

# 5. Contributor document operations & n8n execution tracking
initial_exec = get_latest_n8n_execution()
initial_id = initial_exec[0] if initial_exec else 0

run_id = int(time.time())
test_fname = f"sec_policy_e2e_{run_id}.txt"
doc_text = (
    f"Enterprise Security Policy {run_id}: All employees must enable hardware-backed multi-factor "
    "authentication. Workstations must lock after 3 minutes of inactivity. "
    "Data classification requires labeling documents as Public, Internal, or Confidential."
)
st, upload_resp = request_json(
    "/documents/upload",
    method="POST",
    token=contrib_token,
    files={"file": (test_fname, doc_text, "text/plain")}
)
print(f"5a. Contributor upload -> HTTP {st}, doc_id={upload_resp.get('document_id')}")
assert st == 200, f"Upload failed: {upload_resp}"
created_doc_id = upload_resp["document_id"]

time.sleep(2)
exec_after_upload = get_latest_n8n_execution()
print(f"5b. n8n execution after upload -> id={exec_after_upload[0]}, mode={exec_after_upload[2]}, status={exec_after_upload[3]}")
assert exec_after_upload[0] > initial_id, "No new n8n execution triggered on upload!"
assert exec_after_upload[2] == "webhook" and exec_after_upload[3] == "success", f"n8n webhook execution failed: {exec_after_upload}"

# 6. Query with LangGraph workflow
st, query_resp = request_json(
    "/query",
    method="POST",
    token=contrib_token,
    data={"question": "What is the inactivity lock timeout in the security policy?", "top_k": 3, "workflow": "agentic"}
)
print(f"6a. Query via LangGraph agentic workflow -> HTTP {st}, workflow={query_resp.get('workflow')}")
print(f"    Answer: {query_resp.get('answer', '')[:120]}...")
print(f"    Sources count: {len(query_resp.get('sources', []))}")
assert st == 200, f"Query failed: {query_resp}"
assert len(query_resp.get("sources", [])) > 0, "No sources retrieved!"

# 7. Document soft-delete and n8n execution tracking
pre_del_exec = get_latest_n8n_execution()
pre_del_id = pre_del_exec[0] if pre_del_exec else 0

st, del_resp = request_json(f"/documents/{created_doc_id}", method="DELETE", token=contrib_token)
print(f"7a. Contributor soft-delete -> HTTP {st}, status={del_resp.get('status')}")
assert st == 200

time.sleep(2)
exec_after_delete = get_latest_n8n_execution()
print(f"7b. n8n execution after delete -> id={exec_after_delete[0]}, mode={exec_after_delete[2]}, status={exec_after_delete[3]}")
assert exec_after_delete[0] > pre_del_id, "No new n8n execution triggered on delete!"
assert exec_after_delete[2] == "webhook" and exec_after_delete[3] == "success", f"n8n delete webhook execution failed: {exec_after_delete}"

# 8. Cross-tenant isolation verification
cmd_create_tenant = [
    "docker", "exec", "enterprise_rag_backend", "python", "-c",
    "from app.auth.dependencies import get_user_store; from app.auth.models import Role; s = get_user_store(); s.create_tenant('tenant_beta', 'Beta Org') if not s.get_tenant('tenant_beta') else None; s.create_user('beta_admin@beta.local', 'BetaSecure2026!', role=Role.ADMIN.value, tenant_id='tenant_beta') if not s.get_user_by_email('beta_admin@beta.local') else None"
]
subprocess.run(cmd_create_tenant, check=True)

st, beta_login = request_json("/auth/login", method="POST", data={"email": "beta_admin@beta.local", "password": "BetaSecure2026!"})
assert st == 200
beta_token = beta_login["access_token"]

beta_fname = f"beta_secret_plan_{run_id}.txt"
st, beta_upload = request_json(
    "/documents/upload",
    method="POST",
    token=beta_token,
    files={"file": (beta_fname, f"Project Orion {run_id}: Quantum encryption keys are stored in vault B-9.", "text/plain")}
)
assert st == 200, f"Beta upload failed: {beta_upload}"
beta_doc_id = beta_upload["document_id"]
print(f"8a. Tenant Beta uploaded secret doc -> doc_id={beta_doc_id}")

# Default tenant user tries to query beta doc explicitly
st, cross_query = request_json(f"/documents/{beta_doc_id}", token=contrib_token)
print(f"8b. Default tenant user accessing beta doc -> HTTP {st} (Expected: 404 Not Found)")
assert st == 404, f"Expected 404, got {st}"

# Default tenant general query for quantum encryption keys
st, general_query = request_json(
    "/query",
    method="POST",
    token=contrib_token,
    data={"question": "Where are quantum encryption keys stored in Project Orion?", "top_k": 5}
)
retrieved_sources = [s.get("source", "") for s in general_query.get("sources", [])]
print(f"8c. Cross-tenant retrieval check: Sources retrieved by default tenant: {retrieved_sources}")
assert beta_fname not in retrieved_sources, "SECURITY LEAK: Beta document retrieved by default tenant!"
print("    PASSED: Zero cross-tenant leakage.")

# 9. Health Monitoring workflow status
cmd_health_wf = [
    "docker", "run", "--rm", "-v", "enterprise_rag_n8n_data:/data",
    "python:3.11-alpine", "python", "-c",
    "import sqlite3; conn = sqlite3.connect('/data/database.sqlite'); c = conn.cursor(); c.execute('SELECT count(*) FROM execution_entity WHERE mode = \"trigger\" AND status = \"success\"'); print(c.fetchone()[0])"
]
res_health = subprocess.run(cmd_health_wf, capture_output=True, text=True)
health_count = int(res_health.stdout.strip())
print(f"9. Independent n8n Health Monitoring successful trigger executions count: {health_count}")
assert health_count > 0, "No Health Monitoring executions found!"

print("\n=== ALL E2E VERIFICATIONS PASSED WITH 100% SUCCESS ===")
