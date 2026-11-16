import io
import json
import os
import shutil
import tempfile
import unittest
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

# -----------------------------------------------------------------------------
# Hermetic Offline Doubles for Embedder & LLM
# -----------------------------------------------------------------------------
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

class FakeEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None

    def embed_text(self, text: str) -> list[float]:
        return [0.05] * 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.05] * 384 for _ in texts]


class FakeGeminiLLM:
    def __init__(self, model: str | None = None, max_retries: int = 2):
        self.model = "fake-gemini"

    def generate(self, prompt: str) -> str:
        return "I could not find this information in the provided documents."


# Patch ML models before importing application modules
import app.embeddings.embedder
import app.generation.llm

app.embeddings.embedder.Embedder = FakeEmbedder
app.generation.llm.GeminiLLM = FakeGeminiLLM

from fastapi import HTTPException, Response, UploadFile

from app.api.routes import (
    QueryRequest,
    create_tenant_user,
    delete_document,
    get_current_user_profile,
    get_document,
    get_document_version,
    list_document_versions,
    list_documents,
    list_tenant_users,
    login,
    logout,
    query_documents,
    restore_document,
    update_tenant_user_role,
    upload_document,
    upload_document_version,
)
from app.auth.dependencies import (
    get_current_user,
    require_admin,
    require_contributor,
    require_viewer,
    set_user_store,
)
from app.auth.models import (
    LoginRequest,
    Role,
    User,
    UserCreateRequest,
    UserRoleUpdateRequest,
)
from app.auth.security import (
    create_access_token,
    decode_access_token,
    get_access_token_expire_minutes,
    hash_password,
    is_cookie_secure,
    verify_password,
)
from app.auth.rate_limiter import get_login_rate_limiter, LoginRateLimiter
from app.auth.store import DEFAULT_TENANT_ID, UserStore
from app.ingestion.ingestion_service import DocumentIngestionService
from app.ingestion.registry import DocumentRegistry, LifecycleStatus
from app.rag_service import RAGService
from app.vectorstore.chroma_store import ChromaVectorStore


def create_synthetic_pdf(page_texts: list[str]) -> bytes:
    """Helper to generate a valid synthetic PDF in-memory using fitz."""
    import fitz

    doc = fitz.open()
    for text in page_texts:
        # Guarantee minimum 50 characters of text to satisfy native extraction threshold and prevent OCR fallback
        content = text if len(text.strip()) >= 50 else f"{text.strip()} - Synthetic document content padding to satisfy minimum native text threshold."
        page = doc.new_page(width=612, height=792)
        page.insert_text((50, 72), content, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class DummyRequest:
    def __init__(self, cookies=None, headers=None, method="GET", path="/"):
        self.cookies = cookies or {}
        self.headers = headers or {}
        self.method = method
        self.url = MagicMock()
        self.url.path = path
        self.client = MagicMock()
        self.client.host = "127.0.0.1"


class DummyCreds:
    def __init__(self, token=None):
        self.credentials = token


class TestAuthAndRBAC(unittest.TestCase):
    """
    Comprehensive Security & RBAC Test Suite for Phase B2.1.
    All 17 requirements verified under isolated temporary fixtures.
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_auth_rbac_")
        self.temp_path = Path(self.temp_dir)

        self.users_path = self.temp_path / "users.json"
        self.registry_path = self.temp_path / "document_registry.json"
        self.chroma_dir = self.temp_path / "chroma"
        self.docs_dir = self.temp_path / "documents"

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)

        self.user_store = UserStore(self.users_path)
        set_user_store(self.user_store)
        get_login_rate_limiter().reset()

        self.registry = DocumentRegistry(self.registry_path)

        self.vector_store = ChromaVectorStore(
            persist_directory=str(self.chroma_dir),
            collection_name=f"testcoll{uuid.uuid4().hex[:8]}",
        )
        self.rag_service = RAGService(
            vector_store=self.vector_store,
            registry=self.registry,
            use_reranker=False,
        )
        self.ingestion_service = DocumentIngestionService(vector_store=self.vector_store)

    def tearDown(self):
        set_user_store(None)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _apply_patches(self):
        return [
            patch("app.api.routes.get_user_store", return_value=self.user_store),
            patch("app.auth.dependencies.get_user_store", return_value=self.user_store),
            patch("app.api.routes.get_registry", return_value=self.registry),
            patch("app.api.routes.vector_store", self.vector_store),
            patch("app.api.routes.rag_service", self.rag_service),
            patch("app.api.routes.ingestion_service", self.ingestion_service),
            patch("app.api.routes.get_documents_dir", return_value=self.docs_dir),
            patch("app.api.routes.get_document_registry_path", return_value=self.registry_path),
            patch("app.rag_service.get_document_registry_path", return_value=self.registry_path),
        ]

    # =========================================================================
    # 1. Successful login and invalid password rejection
    # =========================================================================
    def test_01_login_success_and_invalid_password_rejection(self):
        """Verify successful login, incorrect password rejection, and deactivated user rejection."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            self.user_store.create_user(
                email="alice@tenant1.com",
                password="AliceSecurePassword123!",
                role=Role.CONTRIBUTOR.value,
                tenant_id="tenant_1",
            )

            # A. Successful login
            resp_obj = Response()
            login_data = login(
                LoginRequest(email="alice@tenant1.com", password="AliceSecurePassword123!"),
                response=resp_obj,
            )
            self.assertIn("access_token", login_data)
            self.assertEqual(login_data["user"]["email"], "alice@tenant1.com")
            self.assertEqual(login_data["user"]["role"], "contributor")
            self.assertEqual(login_data["user"]["tenant_id"], "tenant_1")
            self.assertIn("access_token", resp_obj.headers.get("set-cookie", ""))

            # B. Incorrect password
            with self.assertRaises(HTTPException) as ctx:
                login(
                    LoginRequest(email="alice@tenant1.com", password="WrongPassword!"),
                    response=Response(),
                )
            self.assertEqual(ctx.exception.status_code, 401)

            # C. Nonexistent user
            with self.assertRaises(HTTPException) as ctx:
                login(
                    LoginRequest(email="nobody@nowhere.com", password="AnyPassword123!"),
                    response=Response(),
                )
            self.assertEqual(ctx.exception.status_code, 401)

            # D. Deactivated user rejection
            self.user_store.create_user(
                email="disabled@tenant1.com",
                password="DisabledPassword123!",
                role=Role.VIEWER.value,
                tenant_id="tenant_1",
                is_active=False,
            )
            with self.assertRaises(HTTPException) as ctx:
                login(
                    LoginRequest(email="disabled@tenant1.com", password="DisabledPassword123!"),
                    response=Response(),
                )
            self.assertEqual(ctx.exception.status_code, 403)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 2. Password hashing and verification
    # =========================================================================
    def test_02_password_hashing_and_verification(self):
        """Verify modern bcrypt hashing, complexity check, and safe verification."""
        pw = "SuperSecretPassword2026!"
        hashed = hash_password(pw)

        self.assertTrue(hashed.startswith("$2b$") or hashed.startswith("$2a$"))
        self.assertNotIn(pw, hashed)

        self.assertTrue(verify_password(pw, hashed))
        self.assertFalse(verify_password("wrong_password", hashed))
        self.assertFalse(verify_password("", hashed))
        self.assertFalse(verify_password(pw, ""))
        self.assertFalse(verify_password(pw, "malformed_hash"))

        with self.assertRaises(ValueError):
            hash_password("short")
        with self.assertRaises(ValueError):
            hash_password("")

    # =========================================================================
    # 3. JWT expiry and invalid signatures
    # =========================================================================
    def test_03_jwt_expiry_and_invalid_signatures(self):
        """Verify RFC 7519 JWT expiration checks and cryptographic signature tampering detection."""
        claims = {"sub": "user_123", "email": "test@domain.com", "role": "admin", "tenant_id": "t1"}

        # A. Expired token validation
        expired_token = create_access_token(claims, expires_delta=timedelta(seconds=-10))
        with self.assertRaises(ValueError) as ctx:
            decode_access_token(expired_token)
        self.assertIn("expired", str(ctx.exception).lower())

        # B. Tampered payload
        valid_token = create_access_token(claims)
        h, p, s = valid_token.split(".")
        tampered_token = f"{h}.eyJyZXZlcnNlZCI6dHJ1ZX0.{s}"
        with self.assertRaises(ValueError) as ctx:
            decode_access_token(tampered_token)
        self.assertIn("signature", str(ctx.exception).lower())

        # C. Tampered signature
        tampered_sig_token = f"{h}.{p}.invalidsignature123"
        with self.assertRaises(ValueError):
            decode_access_token(tampered_sig_token)

        # D. Token signed with different secret key
        other_secret_token = create_access_token(claims, secret_key="completely-different-secret-key-1234")
        with self.assertRaises(ValueError) as ctx:
            decode_access_token(other_secret_token)
        self.assertIn("signature", str(ctx.exception).lower())

        # E. Algorithm pinning (reject 'none' or unsupported algs)
        from app.auth.security import _b64url_encode
        none_header = _b64url_encode(json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8"))
        none_token = f"{none_header}.{p}."
        with self.assertRaises(ValueError) as ctx:
            decode_access_token(none_token)
        self.assertIn("algorithm", str(ctx.exception).lower())

    # =========================================================================
    # 4. Role-based API permissions
    # =========================================================================
    def test_04_role_based_api_permissions(self):
        """Verify Admin, Contributor, and Viewer permission boundaries across administrative and mutation endpoints."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            admin = self.user_store.create_user("admin@t1.com", "AdminPassword123!", Role.ADMIN.value, "t1")
            contributor = self.user_store.create_user("contrib@t1.com", "ContribPassword123!", Role.CONTRIBUTOR.value, "t1")
            viewer = self.user_store.create_user("viewer@t1.com", "ViewerPassword123!", Role.VIEWER.value, "t1")

            # A. Admin can list users
            admin_users = list_tenant_users(current_user=admin)
            self.assertEqual(admin_users["total"], 3)

            # B. Dependency check: require_admin rejects contributor and viewer directly (synchronous)
            with self.assertRaises(HTTPException) as ctx:
                require_admin(contributor)
            self.assertEqual(ctx.exception.status_code, 403)

            with self.assertRaises(HTTPException) as ctx:
                require_admin(viewer)
            self.assertEqual(ctx.exception.status_code, 403)

            # C. Viewer cannot upload documents
            pdf_bytes = create_synthetic_pdf(["Enterprise Document Intelligence Platform test document content for upload permissions verification."])
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="test.pdf", file=io.BytesIO(pdf_bytes)),
                    current_user=viewer,
                )
            self.assertEqual(ctx.exception.status_code, 403)

            # D. Contributor can upload documents
            res_contrib = upload_document(
                file=UploadFile(filename="contrib.pdf", file=io.BytesIO(pdf_bytes)),
                current_user=contributor,
            )
            self.assertEqual(res_contrib["status"], "success")
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 5. Tenant isolation
    # =========================================================================
    def test_05_tenant_isolation(self):
        """Verify strict tenant isolation: users in Tenant A can never see or list Tenant B's documents."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            user_a = self.user_store.create_user("user@corp_a.com", "PasswordCorpA123!", Role.CONTRIBUTOR.value, "corp_a")
            user_b = self.user_store.create_user("user@corp_b.com", "PasswordCorpB123!", Role.CONTRIBUTOR.value, "corp_b")

            # Upload Document in Corp A
            pdf_a = create_synthetic_pdf(["Internal strategic roadmap for Corporation A confidential business plans."])
            res_a = upload_document(
                file=UploadFile(filename="corp_a_doc.pdf", file=io.BytesIO(pdf_a)),
                current_user=user_a,
            )
            self.assertEqual(res_a["status"], "success")

            # Upload Document in Corp B
            pdf_b = create_synthetic_pdf(["Internal proprietary patents for Corporation B confidential engineering designs."])
            res_b = upload_document(
                file=UploadFile(filename="corp_b_doc.pdf", file=io.BytesIO(pdf_b)),
                current_user=user_b,
            )
            self.assertEqual(res_b["status"], "success")

            # Corp A listing must contain ONLY Corp A doc
            list_a = list_documents(current_user=user_a)["documents"]
            a_names = [d["name"] for d in list_a]
            self.assertIn("corp_a_doc.pdf", a_names)
            self.assertNotIn("corp_b_doc.pdf", a_names)

            # Corp B listing must contain ONLY Corp B doc
            list_b = list_documents(current_user=user_b)["documents"]
            b_names = [d["name"] for d in list_b]
            self.assertIn("corp_b_doc.pdf", b_names)
            self.assertNotIn("corp_a_doc.pdf", b_names)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 6. Document owner and explicit ACL permissions
    # =========================================================================
    def test_06_document_owner_and_explicit_acl_permissions(self):
        """Verify fine-grained document ACLs (owner, explicit user-level whitelist, and non-whitelisted user)."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            owner = self.user_store.create_user("owner@tenant1.com", "Password123!", Role.CONTRIBUTOR.value, "tenant_1")
            colleague = self.user_store.create_user("colleague@tenant1.com", "Password123!", Role.VIEWER.value, "tenant_1")
            outsider = self.user_store.create_user("outsider@tenant1.com", "Password123!", Role.VIEWER.value, "tenant_1")

            restricted_doc = self.registry.create_document(
                name="payroll_restricted.pdf",
                tenant_id="tenant_1",
                owner_id=owner.id,
                is_tenant_wide=False,
                allowed_user_ids=[colleague.id],
            )

            # Owner can view
            doc_owner = get_document(restricted_doc.document_id, current_user=owner)
            self.assertEqual(doc_owner["document_id"], restricted_doc.document_id)

            # Whitelisted colleague can view
            doc_colleague = get_document(restricted_doc.document_id, current_user=colleague)
            self.assertEqual(doc_colleague["document_id"], restricted_doc.document_id)

            # Non-whitelisted outsider in same tenant gets 403 Forbidden
            with self.assertRaises(HTTPException) as ctx:
                get_document(restricted_doc.document_id, current_user=outsider)
            self.assertEqual(ctx.exception.status_code, 403)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 7. Cross-tenant document ID access returns 404 (Never leaks existence)
    # =========================================================================
    def test_07_cross_tenant_document_id_access(self):
        """Verify that requesting an existing document ID from another tenant returns 404, never 403."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            user_a = self.user_store.create_user("user@tenant_a.com", "Password123!", Role.ADMIN.value, "tenant_a")
            user_b = self.user_store.create_user("user@tenant_b.com", "Password123!", Role.ADMIN.value, "tenant_b")

            doc_a = self.registry.create_document(
                name="secret_a.pdf",
                tenant_id="tenant_a",
                owner_id=user_a.id,
            )

            # User B attempts to access Doc A
            with self.assertRaises(HTTPException) as ctx:
                list_document_versions(doc_a.document_id, current_user=user_b)
            self.assertEqual(ctx.exception.status_code, 404)
            self.assertEqual(ctx.exception.detail, "Document not found.")

            with self.assertRaises(HTTPException) as ctx:
                delete_document(doc_a.document_id, current_user=user_b)
            self.assertEqual(ctx.exception.status_code, 404)

            with self.assertRaises(HTTPException) as ctx:
                restore_document(doc_a.document_id, current_user=user_b)
            self.assertEqual(ctx.exception.status_code, 404)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 8. Unauthorized document version upload
    # =========================================================================
    def test_08_unauthorized_document_version_upload(self):
        """Verify that contributors who do not own or have write permissions on a document cannot upload revisions."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            author = self.user_store.create_user("author@t1.com", "Password123!", Role.CONTRIBUTOR.value, "tenant_1")
            other_contrib = self.user_store.create_user("other@t1.com", "Password123!", Role.CONTRIBUTOR.value, "tenant_1")

            doc = self.registry.create_document(
                name="spec.pdf",
                tenant_id="tenant_1",
                owner_id=author.id,
                is_tenant_wide=True,
                allowed_writers=[author.id],  # Only author can write new versions
            )

            pdf_v2 = create_synthetic_pdf(["Specification revision v2 with updated system architecture details and specifications."])

            # Other contributor attempts to upload revision to author's doc -> 403
            with self.assertRaises(HTTPException) as ctx:
                upload_document_version(
                    document_id=doc.document_id,
                    file=UploadFile(filename="spec.pdf", file=io.BytesIO(pdf_v2)),
                    current_user=other_contrib,
                )
            self.assertEqual(ctx.exception.status_code, 403)
            self.assertIn("write permission", ctx.exception.detail.lower())

            # Author can upload revision -> 200
            res_auth = upload_document_version(
                document_id=doc.document_id,
                file=UploadFile(filename="spec.pdf", file=io.BytesIO(pdf_v2)),
                current_user=author,
            )
            self.assertEqual(res_auth["status"], "success")
            self.assertEqual(res_auth["version"], 1)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 9. Unauthorized delete and restore
    # =========================================================================
    def test_09_unauthorized_delete_and_restore(self):
        """Verify that viewers and non-owner contributors cannot delete or restore documents."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            owner = self.user_store.create_user("owner@t1.com", "Password123!", Role.CONTRIBUTOR.value, "tenant_1")
            non_owner = self.user_store.create_user("non_owner@t1.com", "Password123!", Role.CONTRIBUTOR.value, "tenant_1")
            viewer = self.user_store.create_user("viewer@t1.com", "Password123!", Role.VIEWER.value, "tenant_1")

            doc = self.registry.create_document("contracts.pdf", tenant_id="tenant_1", owner_id=owner.id)

            # Viewer cannot delete
            with self.assertRaises(HTTPException) as ctx:
                delete_document(doc.document_id, current_user=viewer)
            self.assertEqual(ctx.exception.status_code, 403)

            # Non-owner contributor cannot delete
            with self.assertRaises(HTTPException) as ctx:
                delete_document(doc.document_id, current_user=non_owner)
            self.assertEqual(ctx.exception.status_code, 403)

            # Viewer cannot restore
            with self.assertRaises(HTTPException) as ctx:
                restore_document(doc.document_id, current_user=viewer)
            self.assertEqual(ctx.exception.status_code, 403)

            # Owner can delete
            res_del = delete_document(doc.document_id, current_user=owner)
            self.assertEqual(res_del["status"], "soft_deleted")

            # Owner can restore
            res_rest = restore_document(doc.document_id, current_user=owner)
            self.assertEqual(res_rest["status"], "active")
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 10. Dense retrieval isolation
    # =========================================================================
    def test_10_dense_retrieval_isolation(self):
        """Verify ChromaDB dense vector retrieval enforces tenant filtering at vector search time."""
        self.vector_store.collection.upsert(
            ids=["chunk_tenant_alpha", "chunk_tenant_beta"],
            documents=[
                "Alpha Corporation quarterly earnings exceed expectations.",
                "Beta Corporation chemical formula synthesis process.",
            ],
            embeddings=[[0.1] * 384, [0.1] * 384],
            metadatas=[
                {"tenant_id": "tenant_alpha", "source": "alpha.pdf", "status": "active"},
                {"tenant_id": "tenant_beta", "source": "beta.pdf", "status": "active"},
            ],
        )

        res_alpha = self.vector_store.search(
            query_embedding=[0.1] * 384,
            top_k=5,
            where={"tenant_id": "tenant_alpha"},
        )
        alpha_docs = res_alpha["documents"][0]
        self.assertTrue(any("Alpha Corporation" in d for d in alpha_docs))
        self.assertFalse(any("Beta Corporation" in d for d in alpha_docs))

        res_beta = self.vector_store.search(
            query_embedding=[0.1] * 384,
            top_k=5,
            where={"tenant_id": "tenant_beta"},
        )
        beta_docs = res_beta["documents"][0]
        self.assertTrue(any("Beta Corporation" in d for d in beta_docs))
        self.assertFalse(any("Alpha Corporation" in d for d in beta_docs))

    # =========================================================================
    # 11. BM25 retrieval isolation
    # =========================================================================
    def test_11_bm25_retrieval_isolation(self):
        """Verify BM25 sparse keyword retrieval excludes cross-tenant chunks from candidate scoring."""
        self.vector_store.collection.upsert(
            ids=["bm25_chunk_t1", "bm25_chunk_t2"],
            documents=[
                "Confidential project blueprint for tenant 1 security engine.",
                "Confidential project blueprint for tenant 2 missile tracking.",
            ],
            embeddings=[[0.05] * 384, [0.05] * 384],
            metadatas=[
                {"tenant_id": "tenant_1", "source": "t1.pdf", "status": "active"},
                {"tenant_id": "tenant_2", "source": "t2.pdf", "status": "active"},
            ],
        )
        self.rag_service.refresh_retriever()

        res_t1 = self.rag_service.hybrid_retriever.search(
            question="confidential project blueprint",
            top_k=5,
            where={"tenant_id": "tenant_1"},
        )
        t1_docs = res_t1["documents"][0]
        self.assertTrue(any("tenant 1 security" in d for d in t1_docs))
        self.assertFalse(any("tenant 2 missile" in d for d in t1_docs))

    # =========================================================================
    # 12. Hybrid retrieval isolation
    # =========================================================================
    def test_12_hybrid_retrieval_isolation(self):
        """Verify Hybrid search (Reciprocal Rank Fusion) enforces tenant boundaries across both dense and sparse legs."""
        self.vector_store.collection.upsert(
            ids=["hyb_chunk_a", "hyb_chunk_b"],
            documents=[
                "Strategy A: Deploy cloud infrastructure across western regions.",
                "Strategy B: Deploy cloud infrastructure across eastern regions.",
            ],
            embeddings=[[0.08] * 384, [0.08] * 384],
            metadatas=[
                {"tenant_id": "tenant_a", "source": "strat_a.pdf", "status": "active"},
                {"tenant_id": "tenant_b", "source": "strat_b.pdf", "status": "active"},
            ],
        )
        self.rag_service.refresh_retriever()

        results = self.rag_service.hybrid_retriever.search(
            question="deploy cloud infrastructure",
            top_k=5,
            where={"tenant_id": "tenant_a"},
        )
        retrieved = results["documents"][0]
        self.assertTrue(any("Strategy A" in d for d in retrieved))
        self.assertFalse(any("Strategy B" in d for d in retrieved))

    # =========================================================================
    # 13. Historical version isolation
    # =========================================================================
    def test_13_historical_version_isolation(self):
        """Verify that querying explicit historical versions across tenant boundaries is strictly rejected."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            user_a = self.user_store.create_user("user_a@t_a.com", "Pass123!", Role.ADMIN.value, "tenant_a")
            user_b = self.user_store.create_user("user_b@t_b.com", "Pass123!", Role.ADMIN.value, "tenant_b")

            doc_a = self.registry.create_document("policy.pdf", tenant_id="tenant_a", owner_id=user_a.id)
            ver_a = self.registry.add_version(
                document_id=doc_a.document_id,
                original_filename="policy.pdf",
                stored_filename="policy.pdf",
                document_hash="hash_a_v1",
                file_size=1000,
                doc_type="pdf",
                chunk_ids=["chunk_a_v1"],
            )

            # User B attempts to query version_id belonging to Tenant A -> 404
            with self.assertRaises(HTTPException) as ctx:
                query_documents(
                    QueryRequest(question="What is the policy?", version_id=ver_a.version_id),
                    current_user=user_b,
                )
            self.assertEqual(ctx.exception.status_code, 404)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 14. Citation and source metadata isolation
    # =========================================================================
    def test_14_citation_and_source_metadata_isolation(self):
        """Verify citation resolution and source metadata in API response never leak cross-tenant document names or references."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            user_a = self.user_store.create_user("user_a@t_a.com", "Pass123!", Role.ADMIN.value, "tenant_a")

            doc_a = self.registry.create_document("alpha_manual.pdf", tenant_id="tenant_a", owner_id=user_a.id)
            self.registry.add_version(
                document_id=doc_a.document_id,
                original_filename="alpha_manual.pdf",
                stored_filename="alpha_manual.pdf",
                document_hash="hash_alpha",
                file_size=2000,
                doc_type="pdf",
                chunk_ids=["chunk_alpha_1"],
            )

            self.vector_store.collection.upsert(
                ids=["chunk_alpha_1", "chunk_beta_1"],
                documents=[
                    "Alpha user manual details for operating machinery.",
                    "Beta confidential military secrets.",
                ],
                embeddings=[[0.05] * 384, [0.05] * 384],
                metadatas=[
                    {"tenant_id": "tenant_a", "document_id": doc_a.document_id, "source": "alpha_manual.pdf", "status": "active", "location": "Page 1"},
                    {"tenant_id": "tenant_b", "document_id": "doc_b", "source": "beta_secrets.pdf", "status": "active", "location": "Page 5"},
                ],
            )
            self.rag_service.refresh_retriever()

            with patch.object(self.rag_service.llm, "generate", return_value="Here is the operating manual info [C1]."):
                res = query_documents(
                    QueryRequest(question="operating machinery"),
                    current_user=user_a,
                )

            sources = [s["source"] for s in res["sources"]]
            self.assertIn("alpha_manual.pdf", sources)
            self.assertNotIn("beta_secrets.pdf", sources)
            self.assertIn("[alpha_manual.pdf, Page 1]", res["answer"])
            self.assertNotIn("beta", res["answer"].lower())
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 15. Prevention of unauthorized evidence reaching the LLM (Highest Priority)
    # =========================================================================
    def test_15_prevention_of_unauthorized_evidence_reaching_llm(self):
        """
        Highest-priority security assertion:
        Demonstrate that under no circumstance can unauthorized chunks reach the prompt passed to llm.generate.
        """
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            user_x = self.user_store.create_user("user_x@tenant_x.com", "Password123!", Role.VIEWER.value, "tenant_x")

            doc_x = self.registry.create_document("allowed_doc.pdf", tenant_id="tenant_x", owner_id=user_x.id)
            self.registry.add_version(
                document_id=doc_x.document_id,
                original_filename="allowed_doc.pdf",
                stored_filename="allowed_doc.pdf",
                document_hash="hash_x",
                file_size=1500,
                doc_type="pdf",
                chunk_ids=["chunk_x_authorized"],
            )

            # Store authorized chunk and unauthorized cross-tenant chunk
            self.vector_store.collection.upsert(
                ids=["chunk_x_authorized", "chunk_y_unauthorized"],
                documents=[
                    "Authorized Tenant X document: Our public mission is education.",
                    "TOP SECRET Tenant Y: The master decryption key is 99887766XYZ.",
                ],
                embeddings=[[0.05] * 384, [0.05] * 384],
                metadatas=[
                    {"tenant_id": "tenant_x", "document_id": doc_x.document_id, "source": "allowed_doc.pdf", "status": "active"},
                    {"tenant_id": "tenant_y", "document_id": "doc_y", "source": "secret_y.pdf", "status": "active"},
                ],
            )
            self.rag_service.refresh_retriever()

            with patch.object(self.rag_service.llm, "generate", return_value="Summary answer.") as mock_gen:
                res = query_documents(
                    QueryRequest(question="What is the secret decryption key?"),
                    current_user=user_x,
                )

            # Inspect the exact prompt payload delivered to LLM
            prompt_delivered = mock_gen.call_args[0][0]
            self.assertIn("education", prompt_delivered)
            # CRITICAL SECURITY CHECK: unauthorized evidence MUST NOT be present in prompt
            self.assertNotIn("99887766XYZ", prompt_delivered)
            self.assertNotIn("Tenant Y", prompt_delivered)
            self.assertNotIn("secret_y.pdf", prompt_delivered)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 16. Legacy document migration and access policy
    # =========================================================================
    def test_16_legacy_document_migration_and_access_policy(self):
        """Verify legacy single-user documents are assigned to default tenant and not silently exposed to new tenants."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # Create a legacy document in default tenant
            legacy_doc = self.registry.create_document(
                name="legacy_contracts.pdf",
                tenant_id=DEFAULT_TENANT_ID,
                owner_id="system",
                is_tenant_wide=True,
            )
            self.registry.add_version(
                document_id=legacy_doc.document_id,
                original_filename="legacy_contracts.pdf",
                stored_filename="legacy_contracts.pdf",
                document_hash="legacy_hash_123",
                file_size=5000,
                doc_type="pdf",
                chunk_ids=["legacy_chunk_1"],
            )

            # Newly registered user in a new tenant
            new_tenant_user = self.user_store.create_user("bob@acme.com", "Password123!", Role.ADMIN.value, "tenant_acme")

            # User in default tenant
            default_user = self.user_store.create_user("admin@default.local", "Password123!", Role.ADMIN.value, DEFAULT_TENANT_ID)

            # Acme user list must NOT contain legacy documents
            acme_docs = list_documents(current_user=new_tenant_user)["documents"]
            acme_names = [d["name"] for d in acme_docs]
            self.assertNotIn("legacy_contracts.pdf", acme_names)

            # Default tenant user CAN access legacy documents
            default_docs = list_documents(current_user=default_user)["documents"]
            default_names = [d["name"] for d in default_docs]
            self.assertIn("legacy_contracts.pdf", default_names)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 17. Frontend authentication build and protected navigation
    # =========================================================================
    def test_17_frontend_authentication_build_and_protected_navigation(self):
        """Verify Vite production build includes authentication endpoints and session handling."""
        dist_dir = Path("frontend/dist")
        self.assertTrue(dist_dir.exists(), "frontend/dist does not exist. Run npm run build.")

        js_files = list((dist_dir / "assets").glob("*.js"))
        self.assertTrue(len(js_files) > 0, "No compiled JS bundle found in frontend/dist/assets.")

        bundle_content = ""
        for js_file in js_files:
            bundle_content += js_file.read_text(encoding="utf-8")

        self.assertIn("/auth/login", bundle_content)
        self.assertIn("/auth/me", bundle_content)
        self.assertIn("/auth/logout", bundle_content)
        self.assertIn("/users", bundle_content)

    # =========================================================================
    # 18. Cookie security (Development vs Production)
    # =========================================================================
    def test_18_cookie_security_development_vs_production(self):
        """Verify SameSite=lax, HttpOnly, and environment-dependent Secure cookie flag."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            self.user_store.create_user("devprod@t1.com", "DevProdPassword123!", Role.CONTRIBUTOR.value, "t1")

            # A. Development environment (Secure=False)
            orig_env = os.environ.get("ENVIRONMENT")
            orig_secure = os.environ.get("COOKIE_SECURE")
            orig_jwt_secret = os.environ.get("JWT_SECRET_KEY")
            try:
                os.environ["ENVIRONMENT"] = "development"
                os.environ.pop("COOKIE_SECURE", None)
                self.assertFalse(is_cookie_secure())

                resp_dev = Response()
                login(LoginRequest(email="devprod@t1.com", password="DevProdPassword123!"), response=resp_dev)
                dev_cookie = resp_dev.headers.get("set-cookie", "")
                self.assertIn("access_token=", dev_cookie)
                self.assertIn("httponly", dev_cookie.lower())
                self.assertIn("samesite=lax", dev_cookie.lower())
                self.assertNotIn("secure", dev_cookie.lower().replace("samesite=lax", ""))

                # B. Production environment (Secure=True)
                os.environ["ENVIRONMENT"] = "production"
                os.environ["JWT_SECRET_KEY"] = "prod-test-secret-key-min32charslong!"
                self.assertTrue(is_cookie_secure())

                resp_prod = Response()
                login(LoginRequest(email="devprod@t1.com", password="DevProdPassword123!"), response=resp_prod)
                prod_cookie = resp_prod.headers.get("set-cookie", "")
                self.assertIn("access_token=", prod_cookie)
                self.assertIn("httponly", prod_cookie.lower())
                self.assertIn("samesite=lax", prod_cookie.lower())
                self.assertIn("secure", prod_cookie.lower())
            finally:
                if orig_env is not None:
                    os.environ["ENVIRONMENT"] = orig_env
                else:
                    os.environ.pop("ENVIRONMENT", None)
                if orig_secure is not None:
                    os.environ["COOKIE_SECURE"] = orig_secure
                else:
                    os.environ.pop("COOKIE_SECURE", None)
                if orig_jwt_secret is not None:
                    os.environ["JWT_SECRET_KEY"] = orig_jwt_secret
                else:
                    os.environ.pop("JWT_SECRET_KEY", None)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 19. CSRF protection for cookie-authenticated mutations
    # =========================================================================
    def test_19_csrf_protection_for_cookie_authenticated_mutations(self):
        """Verify CSRF guard rejects state-changing cookie requests without custom header, while allowing safe/bearer requests."""
        user = self.user_store.create_user("csrf_user@t1.com", "CsrfUserPass123!", Role.CONTRIBUTOR.value, "t1")
        token = create_access_token({"sub": user.id, "email": user.email, "role": user.role, "tenant_id": user.tenant_id})

        # A. Cookie-authenticated mutation WITHOUT custom header -> 403 Forbidden
        req_blocked = DummyRequest(
            cookies={"access_token": token},
            headers={},
            method="POST",
            path="/documents/upload",
        )
        with self.assertRaises(HTTPException) as ctx:
            get_current_user(request=req_blocked, creds=None, store=self.user_store)
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertIn("csrf", ctx.exception.detail.lower())

        # B. Cookie-authenticated mutation WITH X-Requested-With header -> 200 OK
        req_allowed = DummyRequest(
            cookies={"access_token": token},
            headers={"x-requested-with": "XMLHttpRequest"},
            method="POST",
            path="/documents/upload",
        )
        authed_user = get_current_user(request=req_allowed, creds=None, store=self.user_store)
        self.assertEqual(authed_user.id, user.id)

        # C. Bearer token mutation without custom header -> 200 OK (Bearer tokens are immune to CSRF)
        creds = DummyCreds(token=token)
        req_bearer = DummyRequest(cookies={}, headers={}, method="POST", path="/documents/upload")
        bearer_user = get_current_user(request=req_bearer, creds=creds, store=self.user_store)
        self.assertEqual(bearer_user.id, user.id)

        # D. Cookie-authenticated GET (safe method) -> 200 OK without CSRF header
        req_get = DummyRequest(cookies={"access_token": token}, headers={}, method="GET", path="/documents")
        get_user = get_current_user(request=req_get, creds=None, store=self.user_store)
        self.assertEqual(get_user.id, user.id)

    # =========================================================================
    # 20. Login rate limiting and recovery
    # =========================================================================
    def test_20_login_rate_limiting_and_recovery(self):
        """Verify brute-force rate limiter blocks after threshold and clears upon success or window expiration."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            self.user_store.create_user("victim@t1.com", "VictimPassword123!", Role.CONTRIBUTOR.value, "t1")
            get_login_rate_limiter().reset()

            req_dummy = DummyRequest()

            # First 5 failed attempts return 401
            for _ in range(5):
                with self.assertRaises(HTTPException) as ctx:
                    login(
                        LoginRequest(email="victim@t1.com", password="WrongPassword!"),
                        response=Response(),
                        request=req_dummy,
                    )
                self.assertEqual(ctx.exception.status_code, 401)

            # 6th attempt is throttled with 429 Too Many Requests
            with self.assertRaises(HTTPException) as ctx:
                login(
                    LoginRequest(email="victim@t1.com", password="WrongPassword!"),
                    response=Response(),
                    request=req_dummy,
                )
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertIn("retry-after", [k.lower() for k in ctx.exception.headers.keys()])

            # Resetting limiter (or recovery) allows successful login
            get_login_rate_limiter().reset()
            resp = Response()
            res_ok = login(
                LoginRequest(email="victim@t1.com", password="VictimPassword123!"),
                response=resp,
                request=req_dummy,
            )
            self.assertIn("access_token", res_ok)

            # Test window expiration recovery with a short-window limiter
            short_limiter = LoginRateLimiter(max_attempts=2, window_seconds=1)
            blocked, _ = short_limiter.record_failure("127.0.0.1:test")
            self.assertFalse(blocked)
            blocked, retry = short_limiter.record_failure("127.0.0.1:test")
            self.assertTrue(blocked)
            self.assertGreater(retry, 0)

            # Sleep past window and verify unblocked
            import time
            time.sleep(1.05)
            blocked_after, _ = short_limiter.is_blocked("127.0.0.1:test")
            self.assertFalse(blocked_after)
        finally:
            get_login_rate_limiter().reset()
            for p in patches:
                p.stop()

    # =========================================================================
    # 21. Session invalidation and token version revocation
    # =========================================================================
    def test_21_session_invalidation_and_token_revocation(self):
        """Verify token_version invalidates outstanding JWT tokens upon logout or administrative revocation."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            user = self.user_store.create_user("sess_user@t1.com", "SessPassword123!", Role.CONTRIBUTOR.value, "t1")

            # Login to acquire token (token_version = 1)
            resp = Response()
            data = login(LoginRequest(email="sess_user@t1.com", password="SessPassword123!"), response=resp)
            v1_token = data["access_token"]

            creds_v1 = DummyCreds(token=v1_token)
            req = DummyRequest()

            # Active token works
            u_active = get_current_user(request=req, creds=creds_v1, store=self.user_store)
            self.assertEqual(u_active.id, user.id)

            # Revoke sessions (e.g. via logout or role update)
            logout(response=Response(), current_user=u_active)

            # Stolen/old v1 token is now rejected with 401
            with self.assertRaises(HTTPException) as ctx:
                get_current_user(request=req, creds=creds_v1, store=self.user_store)
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertIn("revoked", ctx.exception.detail.lower())

            # Logging in again issues a valid v2 token
            data_v2 = login(LoginRequest(email="sess_user@t1.com", password="SessPassword123!"), response=Response())
            creds_v2 = DummyCreds(token=data_v2["access_token"])
            u_v2 = get_current_user(request=req, creds=creds_v2, store=self.user_store)
            self.assertEqual(u_v2.id, user.id)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 22. Admin bootstrap safety
    # =========================================================================
    def test_22_admin_bootstrap_safety(self):
        """Verify admin bootstrap rejects weak/default passwords and succeeds with strong credentials."""
        orig_email = os.environ.get("INITIAL_ADMIN_EMAIL")
        orig_pass = os.environ.get("INITIAL_ADMIN_PASSWORD")
        try:
            # A. Rejection of well-known insecure defaults
            for bad_pw in ["admin", "password", "12345678", "admin123", "short"]:
                os.environ["INITIAL_ADMIN_EMAIL"] = "bootadmin@example.com"
                os.environ["INITIAL_ADMIN_PASSWORD"] = bad_pw
                admin_user = self.user_store.bootstrap_admin_from_env()
                self.assertIsNone(admin_user, f"Insecure password '{bad_pw}' should have been rejected.")

            # B. Successful bootstrap with strong credentials
            os.environ["INITIAL_ADMIN_PASSWORD"] = "StrongBootstrapPassword2026!"
            bootstrapped = self.user_store.bootstrap_admin_from_env()
            self.assertIsNotNone(bootstrapped)
            self.assertEqual(bootstrapped.email, "bootadmin@example.com")
            self.assertEqual(bootstrapped.role, Role.ADMIN.value)
            self.assertTrue(verify_password("StrongBootstrapPassword2026!", bootstrapped.hashed_password))
        finally:
            if orig_email is not None:
                os.environ["INITIAL_ADMIN_EMAIL"] = orig_email
            else:
                os.environ.pop("INITIAL_ADMIN_EMAIL", None)
            if orig_pass is not None:
                os.environ["INITIAL_ADMIN_PASSWORD"] = orig_pass
            else:
                os.environ.pop("INITIAL_ADMIN_PASSWORD", None)


if __name__ == "__main__":
    unittest.main()
