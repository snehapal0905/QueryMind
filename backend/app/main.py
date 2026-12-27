"""FastAPI entry point: `uvicorn app.main:app --reload` from the backend folder."""
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.routing import Route

from app.api.routes import agent, auth, autopilot, datasets, ml, rag, reports, sql, workspace
from app.config import BACKEND_DIR, IS_CHECKOUT, PACKAGE_DATA, settings
from app.database import SessionLocal, init_db, tenancy
from app.services import accounts

settings.ensure_dirs()
init_db()

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the embedding model in the background so the first question is fast.
    from app.rag.embeddings import get_embedder
    threading.Thread(target=lambda: get_embedder().encode(["warm up"]), daemon=True).start()
    if not settings.local_mode:
        yield
        return
    from app.mcp_server import build
    server = build()  # a new one per start: its session manager can only run once
    _mcp.app = server.streamable_http_app(stateless_http=True)
    async with server.session_manager.run():
        yield


class _Mcp:
    """Serves /mcp. There is no login, so it exists only in local mode; the SDK also rejects
    requests whose Host or Origin is not this computer."""
    app = None

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)


_mcp = _Mcp()


app = FastAPI(
    lifespan=lifespan,
    title="QueryMind AI",
    description="Autonomous AI data scientist: RAG + Text-to-SQL + ML + agents.",
    version="1.0.0",
)

DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
_PUBLIC = ("/api/health", "/api/auth/")


class Guard:
    """Security headers on everything; with accounts on, also who may call the API.

    Plain ASGI, so the owner set here is seen by the route and by the stream it returns."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.inner(scope, receive, send)
        request, path = Request(scope), scope["path"]

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                h.setdefault("X-Content-Type-Options", "nosniff")
                h.setdefault("X-Frame-Options", "DENY")
                h.setdefault("Referrer-Policy", "same-origin")
                if not path.startswith(("/docs", "/redoc")):  # FastAPI's API pages load their scripts from a CDN
                    h.setdefault("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                 "img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
                if settings.accounts and path.startswith("/api/"):
                    h.setdefault("Cache-Control", "no-store")
            await send(message)

        if not settings.accounts or not path.startswith("/api/"):
            return await self.inner(scope, receive, send_with_headers)
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and origin not in DEV_ORIGINS \
                and urlsplit(origin).netloc != request.headers.get("host"):
            return await JSONResponse({"detail": "Request from another site."}, 403)(scope, receive, send_with_headers)
        user_id = await run_in_threadpool(_who, request.cookies.get(auth.COOKIE))
        if user_id is None and not path.startswith(_PUBLIC):
            return await JSONResponse({"detail": "Sign in first."}, 401)(scope, receive, send_with_headers)
        with tenancy.act_as(user_id):
            await self.inner(scope, receive, send_with_headers)


def _who(token: str | None) -> int | None:
    with SessionLocal() as db:
        user = accounts.current(db, token)
        return user.id if user else None


app.add_middleware(Guard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=DEV_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.local_mode:
    # Without this, a web page could point its own domain at 127.0.0.1 (DNS rebinding) and use the API.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.router.routes.append(Route("/mcp", _mcp, methods=["GET", "POST", "DELETE"]))

app.include_router(auth.router)
app.include_router(workspace.router)
app.include_router(autopilot.router)
app.include_router(datasets.router)
app.include_router(sql.router)
app.include_router(rag.router)
app.include_router(ml.router)
app.include_router(agent.router)
app.include_router(reports.router)


@app.exception_handler(accounts.LimitReached)
def limit_reached(_request: Request, exc: accounts.LimitReached) -> JSONResponse:
    return JSONResponse({"detail": str(exc), "limit": True}, 429)


@app.get("/api/health")
def health() -> dict:
    from app.llm import chat
    from app.llm import client as llm
    from app.rag import vector_store
    from app.rag.embeddings import embedder_name
    models = chat.options()
    return {"status": "ok", "local_mode": settings.local_mode, "agent_model": models[0]["label"] if models else None,
            "llm": llm.model_name(), "llm_enabled": llm.is_available(),
            "embedder": embedder_name(), "vector_store": "qdrant (server)" if vector_store.server_url() else "qdrant (local)",
            "sql_engine": "duckdb", "app_db": settings.sqlalchemy_url.split(":")[0]}


# The built React app: inside an installed wheel, backend/static in the container, frontend/dist in a checkout.
_WEB = [PACKAGE_DATA / "web", BACKEND_DIR / "static"] + ([BACKEND_DIR.parent / "frontend" / "dist"] if IS_CHECKOUT else [])
STATIC_DIR = next((d for d in _WEB if (d / "index.html").is_file()), _WEB[0])
if (STATIC_DIR / "index.html").is_file():
    @app.get("/{path:path}", include_in_schema=False)
    def web_app(path: str) -> FileResponse:
        if path.startswith("api/") or path == "mcp":
            raise HTTPException(status_code=404, detail="Not found")
        file = (STATIC_DIR / path).resolve()
        inside = file.is_relative_to(STATIC_DIR) and file.is_file()
        return FileResponse(file if inside else STATIC_DIR / "index.html")  # unknown paths are app routes
