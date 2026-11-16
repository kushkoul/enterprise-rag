import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_cors_origins
from app.logging_config import setup_logging
from app.observability.metrics import record_http_request


setup_logging()


app = FastAPI(
    title="Enterprise RAG Intelligence Assistant",
    description=(
        "AI-powered enterprise document intelligence "
        "system using Retrieval-Augmented Generation."
    ),
    version="1.0.0",
)


@app.middleware("http")
async def prometheus_metrics_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    # Normalize common path roots for bounded Prometheus cardinality
    path = request.url.path
    if path.startswith("/documents/") and path != "/documents/upload":
        path = "/documents/{id}"
    elif path.startswith("/users/") and path != "/users":
        path = "/users/{id}"
    record_http_request(
        method=request.method,
        path=path,
        status_code=response.status_code,
        duration_seconds=duration,
    )
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(allow_credentials=True),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(router)
