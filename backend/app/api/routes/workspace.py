"""Saved models, documents, workspace files and data tools for the web app."""
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import tools
from app.config import settings
from app.database import get_db
from app.services import catalog, dashboards, documents, html_report, model_registry, practice, project_pack

router = APIRouter(prefix="/api", tags=["workspace"])


def _call(db: Session, name: str, args: dict) -> dict:
    ctx = tools.ToolContext(db)
    try:
        return {**tools.call(ctx, name, args), "charts": ctx.charts}
    except tools.ToolError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class TrainRequest(BaseModel):
    dataset: str
    target: str
    features: list[str] | None = None
    thorough: bool = False


class PredictOne(BaseModel):
    values: dict[str, str | float | int | bool | None]


class PredictDataset(BaseModel):
    dataset: str


@router.get("/models")
def models(db: Session = Depends(get_db)) -> list[dict]:
    return [model_registry.summary(m) for m in model_registry.listing(db)]


@router.post("/models")
def train(body: TrainRequest, db: Session = Depends(get_db)) -> dict:
    return _call(db, "train_model", body.model_dump())


@router.post("/models/{model_id}/predict")
def predict(model_id: int, body: PredictOne, db: Session = Depends(get_db)) -> dict:
    return _call(db, "predict_one", {"model_id": model_id, "values": body.values})


@router.post("/models/{model_id}/score")
def score(model_id: int, body: PredictDataset, db: Session = Depends(get_db)) -> dict:
    return _call(db, "predict_with_model", {"model_id": model_id, "dataset": body.dataset})


@router.delete("/models/{model_id}")
def remove_model(model_id: int, db: Session = Depends(get_db)) -> dict:
    try:
        model_registry.delete(db, model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": model_id}


@router.get("/datasets/{dataset_id}/quality")
def quality(dataset_id: int, db: Session = Depends(get_db)) -> dict:
    return _call(db, "check_data_quality", {"dataset": str(dataset_id)})


class NewDashboard(BaseModel):
    name: str
    dataset: str | None = None
    tiles: list[dashboards.Tile] | None = None


class EditDashboard(BaseModel):
    name: str | None = None
    keep: list[int] | None = None  # positions of the tiles to keep, in their new order


class Filters(BaseModel):
    filters: dict[str, list[str]] = {}


def _bad(exc: ValueError, status: int = 400) -> HTTPException:
    return HTTPException(status_code=status, detail=str(exc))


def _dashboard(db: Session, dashboard_id: int):
    try:
        return dashboards.get(db, dashboard_id)
    except ValueError as exc:
        raise _bad(exc, 404) from exc


@router.get("/dashboards")
def list_dashboards(db: Session = Depends(get_db)) -> list[dict]:
    return [dashboards.summary(d) for d in dashboards.listing(db)]


@router.post("/dashboards")
def new_dashboard(body: NewDashboard, db: Session = Depends(get_db)) -> dict:
    try:
        return dashboards.summary(dashboards.create(db, body.name, body.tiles, body.dataset))
    except ValueError as exc:
        raise _bad(exc) from exc


@router.post("/dashboards/{dashboard_id}/data")
def dashboard_data(dashboard_id: int, body: Filters, db: Session = Depends(get_db)) -> dict:
    return dashboards.render(db, _dashboard(db, dashboard_id), body.filters)


@router.post("/dashboards/{dashboard_id}/tiles")
def pin(dashboard_id: int, tile: dashboards.Tile, db: Session = Depends(get_db)) -> dict:
    _dashboard(db, dashboard_id)
    try:
        return dashboards.summary(dashboards.add_tile(db, dashboard_id, tile))
    except ValueError as exc:
        raise _bad(exc) from exc


@router.patch("/dashboards/{dashboard_id}")
def edit_dashboard(dashboard_id: int, body: EditDashboard, db: Session = Depends(get_db)) -> dict:
    row = _dashboard(db, dashboard_id)
    if body.name and body.name.strip():
        row.name = body.name.strip()[:200]
    if body.keep is not None:
        if len(set(body.keep)) != len(body.keep) or not set(body.keep) <= set(range(len(row.tiles))):
            raise HTTPException(status_code=400, detail="Unknown tile position.")
        row.tiles = [row.tiles[i] for i in body.keep]
    db.commit()
    return dashboards.summary(row)


@router.delete("/dashboards/{dashboard_id}")
def remove_dashboard(dashboard_id: int, db: Session = Depends(get_db)) -> dict:
    db.delete(_dashboard(db, dashboard_id))
    db.commit()
    return {"deleted": dashboard_id}


@router.get("/datasets/{dataset_id}/report")
def report(dataset_id: int, focus: str | None = None, db: Session = Depends(get_db)) -> Response:
    try:
        name, text = html_report.build(db, str(dataset_id), focus)
    except ValueError as exc:
        raise _bad(exc) from exc
    from urllib.parse import quote
    return Response(text, media_type="text/html", headers={  # a download, so it never runs on this origin
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}", "X-Content-Type-Options": "nosniff"})


@router.get("/relationships")
def relationships(db: Session = Depends(get_db)) -> list[dict]:
    return catalog.relationships(db)


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)) -> list[dict]:
    return documents.listing(db)


@router.post("/documents")
def add_document(file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict:
    name = Path(file.filename or "document.txt").name
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{Path(name).suffix}"
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            doc = documents.add(db, path, name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": doc.id, "name": doc.name, "chunks": doc.chunks}


@router.delete("/documents/{doc_id}")
def remove_document(doc_id: int, db: Session = Depends(get_db)) -> dict:
    try:
        documents.delete(db, doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": doc_id}


@router.get("/files")
def files() -> list[dict]:
    root = settings.workspace_dir
    if not (settings.local_mode or settings.accounts) or not root.is_dir():
        return []
    found = [p for p in root.rglob("*") if p.is_file()]
    return [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size, "modified": p.stat().st_mtime}
            for p in sorted(found, key=lambda p: -p.stat().st_mtime)[:300]]


@router.delete("/files/{path:path}")
def delete_file(path: str) -> dict:
    root = settings.workspace_dir.resolve()
    real = (root / path).resolve()
    if not (settings.local_mode or settings.accounts) or not real.is_relative_to(root) or not real.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    real.unlink()
    return {"deleted": path}


class Answer(BaseModel):
    answer: str
    hints_used: int = 0


@router.get("/practice/{dataset_id}/next")
def practice_next(dataset_id: int, skill: str | None = None, db: Session = Depends(get_db)) -> dict:
    return {**_ask(practice.upcoming, db, str(dataset_id), skill), "progress": practice.progress(db)}


@router.post("/practice/{dataset_id}/{exercise_id}/check")
def practice_check(dataset_id: int, exercise_id: str, body: Answer, db: Session = Depends(get_db)) -> dict:
    return {**_ask(practice.check, db, str(dataset_id), exercise_id, body.answer, body.hints_used), "progress": practice.progress(db)}


@router.post("/practice/{dataset_id}/{exercise_id}/hint/{number}")
def practice_hint(dataset_id: int, exercise_id: str, number: int, db: Session = Depends(get_db)) -> dict:
    return _ask(practice.hint, db, str(dataset_id), exercise_id, number)


@router.post("/practice/{dataset_id}/{exercise_id}/solution")
def practice_solution(dataset_id: int, exercise_id: str, db: Session = Depends(get_db)) -> dict:
    return _ask(practice.solution, db, str(dataset_id), exercise_id)


def _ask(fn, *args):
    try:
        return fn(*args)
    except ValueError as exc:
        raise _bad(exc) from exc


@router.get("/datasets/{dataset_id}/project")
def project(dataset_id: int, title: str | None = None, author: str = "", focus: str | None = None, db: Session = Depends(get_db)) -> Response:
    from urllib.parse import quote
    name, data, _ = _ask(project_pack.build, db, str(dataset_id), title, author[:80], focus)
    return Response(data, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


@router.get("/files/{path:path}")
def workspace_file(path: str) -> FileResponse:
    """Files the agent made. Always sent as downloads, so agent-written HTML cannot run on this origin."""
    root = settings.workspace_dir.resolve()
    real = (root / path).resolve()
    if not (settings.local_mode or settings.accounts) or not real.is_relative_to(root) or not real.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    image = real.suffix.lower() in {".png", ".jpg", ".jpeg"}
    return FileResponse(real, filename=real.name, content_disposition_type="inline" if image else "attachment",
                        headers={"X-Content-Type-Options": "nosniff"})
