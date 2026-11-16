import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Role(str, Enum):
    ADMIN = "admin"
    CONTRIBUTOR = "contributor"
    VIEWER = "viewer"


@dataclass
class User:
    """Persistent internal user entity."""
    id: str
    email: str
    hashed_password: str
    role: str
    tenant_id: str = "default"
    is_active: bool = True
    token_version: int = 1
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "User":
        return cls(
            id=str(data.get("id", str(uuid.uuid4()))),
            email=str(data.get("email", "")).lower().strip(),
            hashed_password=str(data.get("hashed_password", "")),
            role=str(data.get("role", Role.VIEWER.value)),
            tenant_id=str(data.get("tenant_id", "default")),
            is_active=bool(data.get("is_active", True)),
            token_version=int(data.get("token_version", 1)),
            created_at=str(data.get("created_at", datetime.now(timezone.utc).isoformat())),
            updated_at=str(data.get("updated_at", datetime.now(timezone.utc).isoformat())),
        )


@dataclass
class Tenant:
    """Organization/Tenant entity for multi-tenant isolation."""
    id: str
    name: str
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Tenant":
        return cls(
            id=str(data.get("id", "default")),
            name=str(data.get("name", "Default Organization")),
            created_at=str(data.get("created_at", datetime.now(timezone.utc).isoformat())),
        )


# ---------------------------------------------------------------------------
# API Request & Response Schemas
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255, description="User email address")
    password: str = Field(..., min_length=1, max_length=255, description="User password")


class UserResponse(BaseModel):
    id: str
    email: str
    role: str
    tenant_id: str
    is_active: bool
    created_at: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class UserCreateRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255, description="User email address")
    password: str = Field(..., min_length=8, max_length=255, description="Initial password (min 8 chars)")
    role: str = Field(default=Role.VIEWER.value, description="Assigned role: admin, contributor, or viewer")
    tenant_id: Optional[str] = Field(default=None, description="Tenant ID (defaults to creator's tenant)")


class UserRoleUpdateRequest(BaseModel):
    role: Optional[str] = Field(default=None, description="New role: admin, contributor, or viewer")
    is_active: Optional[bool] = Field(default=None, description="Active status flag")
