
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.dependencies import initialize_services
from app.api.routes.health import router as health_router
from app.api.routes.documents import router as documents_router
from app.api.routes.chat import router as chat_router
from app.api.routes.evaluation import router as evaluation_router


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "app"/ "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage shared resources during application lifetime."""

    services = initialize_services()
    app.state.services = services

    try:
        yield
    finally:
        services.vector_store.close()


app = FastAPI(
    title="Enterprise RAG Intelligence",
    description="An intelligent document retrieval platform.",
    version="0.1.0",
    lifespan=lifespan,
)


# API routes
app.include_router(health_router, prefix="/api")
app.include_router(documents_router, prefix="/api")
app.include_router(chat_router, prefix="/api")
app.include_router(evaluation_router, prefix="/api")


# Frontend
app.mount(
    "/",
    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True,
    ),
    name="frontend",
)
