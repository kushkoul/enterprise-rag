import logging
from typing import Callable, List, Optional

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.models import Role, User
from app.auth.security import decode_access_token
from app.auth.store import UserStore
from app.config import get_data_dir

logger = logging.getLogger(__name__)

# Optional HTTPBearer to allow both Authorization header and cookie auth
security_scheme = HTTPBearer(auto_error=False)

_user_store_instance: Optional[UserStore] = None


def get_user_store() -> UserStore:
    """Returns singleton instance of UserStore pointing to configured data dir."""
    global _user_store_instance
    if _user_store_instance is None:
        store_path = get_data_dir() / "users.json"
        _user_store_instance = UserStore(store_path)
        _user_store_instance.bootstrap_admin_from_env()
    return _user_store_instance


def set_user_store(store: UserStore) -> None:
    """Override singleton for isolated testing."""
    global _user_store_instance
    _user_store_instance = store


def extract_token_and_source(request: Request, creds: Optional[HTTPAuthorizationCredentials]) -> Tuple[Optional[str], str]:
    """
    Extracts JWT and returns (token, auth_source) where auth_source is 'header' or 'cookie'.
    """
    if creds and creds.credentials:
        return creds.credentials.strip(), "header"

    token_cookie = request.cookies.get("access_token")
    if token_cookie:
        return token_cookie.strip(), "cookie"

    return None, "none"


def extract_token(request: Request, creds: Optional[HTTPAuthorizationCredentials]) -> Optional[str]:
    """
    Extracts JWT from either Authorization header or HttpOnly cookie.
    """
    token, _ = extract_token_and_source(request, creds)
    return token


def verify_csrf_protection(request: Request, auth_source: str) -> None:
    """
    Guards state-changing endpoints against Cross-Site Request Forgery (CSRF).
    - Requests authenticated via Authorization: Bearer headers are inherently immune.
    - Requests authenticated solely via HttpOnly cookies must supply a custom header
      (e.g., X-Requested-With, X-CSRF-Token) or safe Sec-Fetch-Site metadata.
    """
    if auth_source != "cookie":
        return
    if request.method not in ("POST", "PUT", "DELETE", "PATCH"):
        return
    if request.url.path in ("/auth/login", "/auth/logout"):
        return

    has_custom_header = bool(
        request.headers.get("x-requested-with")
        or request.headers.get("x-csrf-token")
    )
    sec_fetch_site = request.headers.get("sec-fetch-site", "").lower()
    is_safe_origin = sec_fetch_site in ("same-origin", "same-site")

    if not (has_custom_header or is_safe_origin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF validation failed: missing custom request header for cookie-authenticated state mutation.",
        )


def get_current_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Security(security_scheme),
    store: UserStore = Depends(get_user_store),
) -> User:
    """
    Validates token and returns current authenticated User.
    Raises 401 if missing, invalid, or expired.
    Raises 403 if deactivated or failing CSRF.
    """
    token, source = extract_token_and_source(request, creds)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid bearer token or sign in.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    verify_csrf_protection(request, source)

    try:
        payload = decode_access_token(token)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token claims: missing subject identifier.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = store.get_user_by_id(user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated.",
        )

    token_ver = payload.get("ver")
    if token_ver is not None and getattr(user, "token_version", 1) != token_ver:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been revoked or invalidated. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


def get_current_user_optional(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Security(security_scheme),
    store: UserStore = Depends(get_user_store),
) -> Optional[User]:
    """
    Returns authenticated user if valid token exists, or None without raising 401.
    """
    try:
        token, source = extract_token_and_source(request, creds)
        if not token:
            return None
        payload = decode_access_token(token)
        user_id = payload.get("sub")
        if not user_id:
            return None
        user = store.get_user_by_id(user_id)
        if not user or not user.is_active:
            return None
        token_ver = payload.get("ver")
        if token_ver is not None and getattr(user, "token_version", 1) != token_ver:
            return None
        return user
    except Exception:
        return None


def require_roles(allowed_roles: List[Role]) -> Callable:
    """
    Factory creating a role-enforcing dependency.
    """
    role_values = {r.value for r in allowed_roles}

    def role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in role_values:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied: action requires one of roles {[r.value for r in allowed_roles]} (current: {current_user.role}).",
            )
        return current_user

    return role_checker


# Role-specific dependency shortcuts
require_admin = require_roles([Role.ADMIN])
require_contributor = require_roles([Role.ADMIN, Role.CONTRIBUTOR])
require_viewer = require_roles([Role.ADMIN, Role.CONTRIBUTOR, Role.VIEWER])
