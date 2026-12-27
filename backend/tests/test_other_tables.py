"""Student and staff tables, which have no orders or revenue: each question against hand-written SQL."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from app.services.profiling import profile_dataframe
from app.sql.generator import rule_based_sql

r = np.random.default_rng(3)
N = 400
STUDENTS = pd.DataFrame({
    "student_id": range(1, N + 1), "name": [f"S{i}" for i in range(N)], "gender": r.choice(["Male", "Female"], N),
    "department": r.choice(["CSE", "ECE", "Civil"], N), "semester": r.integers(1, 9, N), "math_score": r.permutation(N) / 4,
    "science_score": r.permutation(N) / 4, "attendance_pct": r.uniform(50, 100, N).round(1), "result": r.choice(["Pass", "Fail"], N, p=[.8, .2])})
STAFF = pd.DataFrame({
    "employee_id": range(N), "department": r.choice(["Sales", "HR", "IT"], N), "job_role": r.choice(["Manager", "Analyst", "Clerk"], N),
    "salary": r.permutation(np.arange(20000, 20000 + 300 * N, 300)), "years_experience": r.integers(0, 30, N),
    "joining_date": pd.Timestamp("2015-01-01") + pd.to_timedelta(r.integers(0, 3600, N), unit="D"), "attrition": r.choice(["Yes", "No"], N, p=[.2, .8])})


def run(frame, question):
    con = duckdb.connect()
    con.register("t", frame)
    out = rule_based_sql(question, "t", profile_dataframe(frame))
    return con.execute(out["sql"]).fetchall(), out, con


def clean(rows):
    return sorted(tuple(sorted(str(round(float(x), 1)) if isinstance(x, (int, float)) or hasattr(x, "quantize") else str(x) for x in row)) for row in rows)


@pytest.mark.parametrize("frame, question, gold", [
    ("students", "number of students by semester", "SELECT semester, COUNT(*) FROM t GROUP BY 1"),
    ("students", "average math score by semester", "SELECT semester, AVG(math_score) FROM t GROUP BY 1"),
    ("students", "students who scored more in math than science", "SELECT COUNT(*) FROM t WHERE math_score > science_score"),
    ("students", "how many students scored less in math than in science", "SELECT COUNT(*) FROM t WHERE math_score < science_score"),
    ("students", "pass percentage by department", "SELECT department, 100.0 * COUNT(*) FILTER (WHERE result = 'Pass') / COUNT(*) FROM t GROUP BY 1"),
    ("students", "failure rate by gender", "SELECT gender, 100.0 * COUNT(*) FILTER (WHERE result = 'Fail') / COUNT(*) FROM t GROUP BY 1"),
    ("students", "top 3 students in each department by math score",
     "SELECT department, student_id, math_score FROM t QUALIFY RANK() OVER (PARTITION BY department ORDER BY math_score DESC) <= 3"),
    ("students", "second highest math score", "SELECT DISTINCT math_score FROM t ORDER BY 1 DESC LIMIT 1 OFFSET 1"),
    ("students", "average attendance of students who failed", "SELECT AVG(attendance_pct) FROM t WHERE result = 'Fail'"),
    ("staff", "average salary of managers in IT", "SELECT AVG(salary) FROM t WHERE job_role = 'Manager' AND department = 'IT'"),
    ("staff", "how many employees are in hr", "SELECT COUNT(*) FROM t WHERE department = 'HR'"),
    ("staff", "second highest salary", "SELECT DISTINCT salary FROM t ORDER BY 1 DESC LIMIT 1 OFFSET 1"),
    ("staff", "third lowest salary in IT", "SELECT DISTINCT salary FROM t WHERE department = 'IT' ORDER BY 1 LIMIT 1 OFFSET 2"),
    ("staff", "how many employees left", "SELECT COUNT(*) FROM t WHERE attrition = 'Yes'"),
    ("staff", "average experience of people who left", "SELECT AVG(years_experience) FROM t WHERE attrition = 'Yes'"),
    ("staff", "salary by department", "SELECT department, AVG(salary) FROM t GROUP BY 1"),
    ("staff", "do people who left earn more than people who stayed", "SELECT attrition, AVG(salary) FROM t GROUP BY 1"),
    ("staff", "how many employees joined in 2020", "SELECT COUNT(*) FROM t WHERE year(joining_date) = 2020"),
    ("staff", "employees joined by year", "SELECT date_trunc('year', joining_date), COUNT(*) FROM t GROUP BY 1"),
    ("staff", "average salary by years of experience", "SELECT years_experience, AVG(salary) FROM t GROUP BY 1"),
    ("staff", "employees earning more than 100000", "SELECT COUNT(*) FROM t WHERE salary > 100000"),
    ("staff", "highest paid employee", "SELECT employee_id, salary FROM t ORDER BY salary DESC LIMIT 1"),
    ("staff", "lowest paid employee in HR", "SELECT employee_id, salary FROM t WHERE department = 'HR' ORDER BY salary LIMIT 1"),
])
def test_against_gold(frame, question, gold):
    rows, out, con = run({"students": STUDENTS, "staff": STAFF}[frame], question)
    if "paid employee" in question:
        rows = rows[:1]
    assert clean(rows) == clean(con.execute(gold).fetchall()) and not out["notes"], (out["sql"], out["notes"], rows[:3])


@pytest.mark.parametrize("question", ["is it better to work in sales", "average math score by attendance"])
def test_a_common_word_is_not_a_department_and_a_fine_scale_is_not_a_grouping(question):
    frame = STAFF if "sales" in question else STUDENTS
    _, out, _ = run(frame, question)
    assert "'IT'" not in out["sql"] and (out["notes"] or "sales" in question)


def test_leavers_against_stayers_shows_both():
    from pathlib import Path
    churn = pd.read_csv(Path(__file__).resolve().parents[2] / "datasets/sample_data/customer_churn.csv")
    rows, out, con = run(churn, "do people who leave pay more than people who stay")
    assert clean(rows) == clean(con.execute("SELECT churn, AVG(monthly_charges) FROM t GROUP BY 1").fetchall()) and not out["notes"]
