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
