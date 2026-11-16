import json
import logging
import os
import shutil
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from app.auth.models import Role, Tenant, User
from app.auth.security import hash_password

logger = logging.getLogger(__name__)

DEFAULT_TENANT_ID = "default"


class UserStore:
    """
    Thread-safe, atomic-write JSON persistence for Tenants and Users.
    Enforces email uniqueness, role constraints, and tenant boundaries.
    """

    def __init__(self, store_path: Path):
        self.store_path = Path(store_path)
        self.lock = threading.Lock()
        self.users: Dict[str, User] = {}  # user_id -> User
        self.email_to_id: Dict[str, str] = {}  # lowercase_email -> user_id
        self.tenants: Dict[str, Tenant] = {}  # tenant_id -> Tenant
        self._last_mtime: float = 0.0
        self.load()

    def _reload_if_stale(self) -> None:
        if self.store_path.exists():
            try:
                mtime = self.store_path.stat().st_mtime
                if mtime > self._last_mtime:
                    self.load()
            except OSError:
                pass

    def load(self) -> None:
        """Loads users and tenants from disk."""
        with self.lock:
            self.users = {}
            self.email_to_id = {}
            self.tenants = {}

            if not self.store_path.exists():
                # Ensure default tenant exists
                self._ensure_default_tenant()
                return

            try:
                self._last_mtime = self.store_path.stat().st_mtime
                with self.store_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not read users store (%s). Starting clean.", exc)
                self._ensure_default_tenant()
                return

            if not isinstance(data, dict):
                self._ensure_default_tenant()
                return

            for t_dict in data.get("tenants", []):
                tenant = Tenant.from_dict(t_dict)
                self.tenants[tenant.id] = tenant

            for u_dict in data.get("users", []):
                user = User.from_dict(u_dict)
                self.users[user.id] = user
                self.email_to_id[user.email.lower()] = user.id

            self._ensure_default_tenant()

    def _ensure_default_tenant(self) -> None:
        """Ensures the baseline default tenant is registered."""
        if DEFAULT_TENANT_ID not in self.tenants:
            self.tenants[DEFAULT_TENANT_ID] = Tenant(
                id=DEFAULT_TENANT_ID,
                name="Default Organization",
                created_at=datetime.now(timezone.utc).isoformat(),
            )

    def _save_unlocked(self) -> None:
        """Atomically saves store data to disk."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 1,
            "tenants": [t.to_dict() for t in self.tenants.values()],
            "users": [u.to_dict() for u in self.users.values()],
        }

        fd, temp_file_path = tempfile.mkstemp(
            prefix="users_",
            suffix=".tmp",
            dir=str(self.store_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(data, tmp_file, indent=2)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            shutil.move(temp_file_path, str(self.store_path))
            if self.store_path.exists():
                try:
                    self._last_mtime = self.store_path.stat().st_mtime
                except OSError:
                    pass
        except Exception:
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError:
                    pass
            raise

    def get_user_by_id(self, user_id: str) -> Optional[User]:
        self._reload_if_stale()
        with self.lock:
            return self.users.get(user_id)

    def get_user_by_email(self, email: str) -> Optional[User]:
        self._reload_if_stale()
        with self.lock:
            uid = self.email_to_id.get(email.lower().strip())
            return self.users.get(uid) if uid else None

    def get_tenant(self, tenant_id: str) -> Optional[Tenant]:
        self._reload_if_stale()
        with self.lock:
            return self.tenants.get(tenant_id)

    def create_tenant(self, tenant_id: str, name: str) -> Tenant:
        with self.lock:
            tid = tenant_id.strip()
            if tid in self.tenants:
                raise ValueError(f"Tenant '{tid}' already exists.")
            tenant = Tenant(
                id=tid,
                name=name.strip(),
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self.tenants[tid] = tenant
            self._save_unlocked()
            return tenant

    def create_user(
        self,
        email: str,
        password: str,
        role: str = Role.VIEWER.value,
        tenant_id: str = DEFAULT_TENANT_ID,
        is_active: bool = True,
    ) -> User:
        clean_email = email.lower().strip()
        if not clean_email or "@" not in clean_email:
            raise ValueError("A valid email address is required.")

        valid_roles = {r.value for r in Role}
        if role not in valid_roles:
            raise ValueError(f"Invalid role '{role}'. Must be one of {valid_roles}.")

        hashed = hash_password(password)

        with self.lock:
            if clean_email in self.email_to_id:
                raise ValueError(f"User with email '{clean_email}' already exists.")

            if tenant_id not in self.tenants:
                # Auto-create tenant if not exists
                self.tenants[tenant_id] = Tenant(
                    id=tenant_id,
                    name=f"Tenant {tenant_id}",
                    created_at=datetime.now(timezone.utc).isoformat(),
                )

            user_id = f"user_{uuid.uuid4().hex[:12]}"
            now_iso = datetime.now(timezone.utc).isoformat()
            user = User(
                id=user_id,
                email=clean_email,
                hashed_password=hashed,
                role=role,
                tenant_id=tenant_id,
                is_active=is_active,
                created_at=now_iso,
                updated_at=now_iso,
            )
            self.users[user_id] = user
            self.email_to_id[clean_email] = user_id
            self._save_unlocked()
            return user

    def update_user(
        self,
        user_id: str,
        role: Optional[str] = None,
        is_active: Optional[bool] = None,
        password: Optional[str] = None,
    ) -> Optional[User]:
        with self.lock:
            user = self.users.get(user_id)
            if not user:
                return None

            if role is not None:
                valid_roles = {r.value for r in Role}
                if role not in valid_roles:
                    raise ValueError(f"Invalid role '{role}'.")
                user.role = role

            if is_active is not None:
                user.is_active = is_active

            if password is not None:
                if len(password) < 8:
                    raise ValueError("Password must be at least 8 characters.")
                user.hashed_password = hash_password(password)

            # Invalidate existing sessions on role, active status, or password modification
            user.token_version = getattr(user, "token_version", 1) + 1
            user.updated_at = datetime.now(timezone.utc).isoformat()
            self._save_unlocked()
            return user

    def revoke_user_sessions(self, user_id: str) -> Optional[User]:
        """Increments user's token_version, immediately invalidating all active JWT sessions."""
        with self.lock:
            user = self.users.get(user_id)
            if not user:
                return None
            user.token_version = getattr(user, "token_version", 1) + 1
            user.updated_at = datetime.now(timezone.utc).isoformat()
            self._save_unlocked()
            return user

    def list_users(self, tenant_id: Optional[str] = None) -> List[User]:
        self._reload_if_stale()
        with self.lock:
            if tenant_id:
                return [u for u in self.users.values() if u.tenant_id == tenant_id]
            return list(self.users.values())

    def delete_user(self, user_id: str) -> bool:
        with self.lock:
            user = self.users.pop(user_id, None)
            if user:
                self.email_to_id.pop(user.email.lower(), None)
                self._save_unlocked()
                return True
            return False

    def bootstrap_admin_from_env(self) -> Optional[User]:
        """
        Idempotently bootstraps the initial administrator account from environment variables:
        INITIAL_ADMIN_EMAIL, INITIAL_ADMIN_PASSWORD, INITIAL_ADMIN_TENANT.
        """
        admin_email = os.getenv("INITIAL_ADMIN_EMAIL", "").strip()
        admin_password = os.getenv("INITIAL_ADMIN_PASSWORD", "").strip()
        admin_tenant = os.getenv("INITIAL_ADMIN_TENANT", DEFAULT_TENANT_ID).strip() or DEFAULT_TENANT_ID

        if not admin_email or not admin_password:
            return None

        # Rejection of insecure default credentials
        INSECURE_PASSWORDS = {"admin", "password", "admin123", "password123", "changeme", "12345678", "secret", "root", "toor"}
        if len(admin_password) < 8 or admin_password.lower() in INSECURE_PASSWORDS:
            logger.warning("Admin bootstrap rejected: INITIAL_ADMIN_PASSWORD is too short or an insecure default.")
            return None

        clean_email = admin_email.lower()
        with self.lock:
            if clean_email in self.email_to_id:
                existing_id = self.email_to_id[clean_email]
                return self.users[existing_id]

        logger.info("Bootstrapping initial administrator: %s (Tenant: %s)", clean_email, admin_tenant)
        return self.create_user(
            email=clean_email,
            password=admin_password,
            role=Role.ADMIN.value,
            tenant_id=admin_tenant,
        )
