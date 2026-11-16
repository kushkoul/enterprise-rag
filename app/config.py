import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root from this file: app/config.py -> parents[1] is project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Explicitly load .env from project root
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH)


def get_data_dir() -> Path:
    """
    Returns the project data directory resolved against PROJECT_ROOT.
    Defaults to PROJECT_ROOT / 'data'.
    If DATA_DIR is absolute, it is used directly.
    If DATA_DIR is relative, it is resolved relative to PROJECT_ROOT.
    """
    raw_data_dir = os.getenv("DATA_DIR", "data").strip()
    if not raw_data_dir:
        raw_data_dir = "data"
    path = Path(raw_data_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def get_chroma_dir() -> Path:
    """
    Returns the ChromaDB persistence directory inside DATA_DIR.
    Ensures directory exists.
    """
    chroma_dir = get_data_dir() / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chroma_dir


def get_documents_dir() -> Path:
    """
    Returns the uploaded documents directory inside DATA_DIR.
    Ensures directory exists.
    """
    docs_dir = get_data_dir() / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    return docs_dir


def get_document_registry_path() -> Path:
    """
    Returns the document registry JSON file path inside DATA_DIR.
    Ensures parent directory exists.
    """
    reg_path = get_data_dir() / "document_registry.json"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    return reg_path


def get_users_store_path() -> Path:
    """
    Returns the users and tenant store JSON file path inside DATA_DIR.
    Ensures parent directory exists.
    """
    users_path = get_data_dir() / "users.json"
    users_path.parent.mkdir(parents=True, exist_ok=True)
    return users_path


def get_jwt_secret_key() -> str:
    """
    Returns the JWT secret key for signing tokens.
    """
    return os.getenv("JWT_SECRET_KEY", "insecure-enterprise-rag-secret-key-change-in-production").strip()


def get_bootstrap_admin_credentials() -> tuple[str, str, str]:
    """
    Returns (email, password, tenant) for bootstrapping admin from environment.
    """
    email = os.getenv("INITIAL_ADMIN_EMAIL", "").strip()
    password = os.getenv("INITIAL_ADMIN_PASSWORD", "").strip()
    tenant = os.getenv("INITIAL_ADMIN_TENANT", "default").strip() or "default"
    return email, password, tenant


DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]


def get_cors_origins(allow_credentials: bool = True) -> list[str]:
    """
    Returns the list of allowed CORS origins.
    Reads CORS_ORIGINS from environment as a comma-separated string.
    Defaults to DEFAULT_CORS_ORIGINS if unset or empty.
    Rejects wildcard '*' when allow_credentials is True to prevent insecure configurations.
    """
    raw_origins = os.getenv("CORS_ORIGINS", "").strip()
    if not raw_origins:
        origins = list(DEFAULT_CORS_ORIGINS)
    else:
        origins = [
            origin.strip()
            for origin in raw_origins.split(",")
            if origin.strip()
        ]
        if not origins:
            origins = list(DEFAULT_CORS_ORIGINS)

    if allow_credentials and any(origin == "*" for origin in origins):
        raise ValueError(
            "Wildcard origin '*' is not allowed when CORS credentials are enabled."
        )

    return origins


def get_tesseract_cmd() -> str | None:
    """
    Returns the path to the Tesseract executable if configured or found.
    Checks TESSERACT_CMD environment variable first, then common Windows installation paths.
    """
    cmd = os.getenv("TESSERACT_CMD", "").strip()
    if cmd:
        return cmd
    if os.name == "nt":
        local_app = os.getenv("LOCALAPPDATA", "")
        candidates = [
            Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe" if local_app else None,
            Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
            Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
        ]
        for candidate in candidates:
            if candidate and candidate.exists():
                return str(candidate)
    return None


def get_ocr_dpi() -> int:
    """Returns the rendering DPI for OCR rasterization (defaults to 200)."""
    raw = os.getenv("OCR_DPI", "200").strip()
    try:
        val = int(raw)
        return val if 72 <= val <= 600 else 200
    except ValueError:
        return 200


def get_ocr_language() -> str:
    """Returns the default OCR language code (defaults to 'eng')."""
    return os.getenv("OCR_LANGUAGE", "eng").strip() or "eng"


def get_n8n_webhook_url() -> str:
    """Returns the configured n8n document lifecycle webhook URL."""
    return os.getenv("N8N_WEBHOOK_URL", "").strip()


def get_n8n_webhook_secret() -> str:
    """Returns the shared integration secret for n8n Header Auth."""
    return os.getenv("N8N_WEBHOOK_SECRET", "").strip()


def get_n8n_encryption_key() -> str:
    """Returns the encryption key for n8n credentials storage."""
    return os.getenv("N8N_ENCRYPTION_KEY", "").strip()
