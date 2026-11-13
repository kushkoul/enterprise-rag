from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_cors_origins
from app.logging_config import setup_logging


setup_logging()


app = FastAPI(
    title="Enterprise RAG Intelligence Assistant",
    description=(
        "AI-powered enterprise document intelligence "
        "system using Retrieval-Augmented Generation."
    ),
    version="1.0.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(allow_credentials=True),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(router)
