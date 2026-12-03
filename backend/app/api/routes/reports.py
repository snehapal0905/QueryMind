from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.database import get_db
from app.database.models import AgentRun, Dataset
from app.services import reports

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _load(run_id: int, db: Session) -> tuple[AgentRun, Dataset]:
    run = db.get(AgentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run, db.get(Dataset, run.dataset_id)


@router.get("/{run_id}.md")
def report_md(run_id: int, db: Session = Depends(get_db)):
    run, ds = _load(run_id, db)
    return Response(reports.markdown(run, ds), media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="querymind_report_{run_id}.md"'})


@router.get("/{run_id}.pdf")
def report_pdf(run_id: int, db: Session = Depends(get_db)):
    run, ds = _load(run_id, db)
    return Response(reports.pdf(run, ds), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="querymind_report_{run_id}.pdf"'})


@router.get("/{run_id}.csv")
def report_csv(run_id: int, db: Session = Depends(get_db)):
    run, _ = _load(run_id, db)
    return Response(reports.csv_bytes(run), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="querymind_results_{run_id}.csv"'})
