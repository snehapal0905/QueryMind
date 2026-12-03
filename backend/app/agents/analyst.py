"""Data Analyst agent: summarise the dataset profile (types, missing data, correlations)."""
import time

from app.agents.context import RunContext
from app.agents.state import AgentState, step


def make_analyst(ctx: RunContext):
    def analyst(state: AgentState) -> dict:
        t0 = time.perf_counter()
        p = ctx.dataset.profile
        cols = p["column_profiles"]
        by_type: dict[str, list[str]] = {}
        for c in cols:
            by_type.setdefault(c["semantic_type"], []).append(c["name"])
        missing = [{"column": c["name"], "pct": c["missing_pct"]} for c in cols if c["missing_pct"] > 0]
        summary = {"table": ctx.dataset.table_name, "rows": p["rows"], "columns": p["columns"],
                   "types": by_type, "missing": missing, "missing_cells_pct": p["missing_cells_pct"],
                   "duplicate_rows": p["duplicate_rows"], "strongest_correlations": p["correlations"][:3]}
        text = (f"{p['rows']:,} rows × {p['columns']} columns; "
                + ", ".join(f"{len(v)} {k}" for k, v in by_type.items())
                + (f"; missing values in {len(missing)} column(s)" if missing else "; no missing values"))
        return {"profile_summary": summary, "trace": step("Data Analyst", text, t0, detail=summary)}
    return analyst
