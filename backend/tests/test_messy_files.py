"""Files as people really have them: what is read, what is said about it, and what must be left alone."""
import pandas as pd
import pytest

from app.services import data_engine


def read(tmp_path, text, name="f.csv", encoding="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(encoding))
    notes = []
    return data_engine.read_file(p, notes), " ".join(notes)


def test_title_rows_above_the_header(tmp_path):
    df, notes = read(tmp_path, 'Sales Report 2024,,,\n,,,\nDate,Product,Qty,Amount\n01/02/2024,Pen,3,"1,200"\n15/02/2024,Book,2,"₹2,500"\n28/02/2024,Pen,1,400\n')
    assert list(df.columns) == ["Date", "Product", "Qty", "Amount"] and list(df["Amount"]) == [1200, 2500, 400]
    assert list(df["Date"].dt.month) == [2, 2, 2] and "above the column names" in notes and "Amount" in notes
    df, _ = read(tmp_path, "Report\nDate,Sales\n2024-01-01,5\n2024-01-02,6\n")
    assert list(df.columns) == ["Date", "Sales"]


def test_an_ordinary_file_is_not_touched(tmp_path):
    df, notes = read(tmp_path, "id,name,marks\n1,Asha,81.5\n2,Ravi,72\n3,Total Care,64\n")
    assert df.shape == (3, 3) and not notes
    df, notes = read(tmp_path, "name\nAsha\nRavi\n")
    assert list(df.columns) == ["name"] and not notes


@pytest.mark.parametrize("values, expected", [
    (["85%", "92%", "70%"], [85, 92, 70]),
    (["Rs. 45000", "Rs. 50000", "Rs.45,000"], [45000, 50000, 45000]),
    (["₹1,20,000", "₹95,500", "-"], [120000, 95500, None]),
    (["$1,200.50", "($300)", "$7"], [1200.5, -300, 7]),
    (["12", "NA", "absent"], None),  # "absent" means something
    (["$5", "₹5", "₹7"], None),  # two currencies cannot be added up
    (["50%", "0.5", "20%"], None),
    (["1,2", "3,4", "5,6"], None),  # not thousands: a list or a decimal comma
])
def test_numbers_written_as_text(tmp_path, values, expected):
    df, notes = read(tmp_path, "who,x\n" + "".join(f'p{i},"{v}"\n' for i, v in enumerate(values)))
    if expected is None:
        assert not pd.api.types.is_numeric_dtype(df["x"])
    else:
        assert [None if pd.isna(v) else v for v in df["x"]] == expected and "x" in notes


def test_two_different_amounts_are_not_a_yes_or_no():
    from app.services.profiling import profile_dataframe
    kinds = {c["name"]: c["semantic_type"] for c in profile_dataframe(pd.DataFrame({"fee": [45000, 50000, 45000], "passed": [0, 1, 1]}))["column_profiles"]}
    assert kinds == {"fee": "numeric", "passed": "boolean"}


def test_phone_numbers_and_codes_stay_text(tmp_path):
    df, _ = read(tmp_path, 'pin,x\n"0,11",a\n"0,22",b\n')
    assert not pd.api.types.is_numeric_dtype(df["pin"])


def test_semicolons_and_decimal_commas(tmp_path):
    df, _ = read(tmp_path, "name;marks;city\nAsha;81,5;Pune\nRavi;72,25;Delhi\n")
    assert list(df["marks"]) == [81.5, 72.25]
    df, _ = read(tmp_path, "name;n\nAsha;1,200\nRavi;3,400\n")  # 1200 or 1.2
    assert not pd.api.types.is_numeric_dtype(df["n"])


def test_a_total_row_is_left_out_only_when_it_adds_up(tmp_path):
    df, notes = read(tmp_path, "dept,students\nCSE,120\nECE,90\nTotal,210\n")
    assert df["students"].sum() == 210 and len(df) == 2 and "Total" in notes
    df, notes = read(tmp_path, "company,students\nCSE,120\nECE,90\nTotal,55\n")  # a company called Total
    assert len(df) == 3 and not notes


def test_dates(tmp_path):
    df, notes = read(tmp_path, "date,v\n01/02/2024,1\n13/02/2024,2\n")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-02-01", "2024-02-13"]
    df, notes = read(tmp_path, "date,v\n01/02/2024,1\n01/13/2024,2\n")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-13"]
    df, notes = read(tmp_path, "date,v\n01/02/2024,1\n03/04/2024,2\n")
    assert list(df["date"].dt.month) == [2, 4] and "day first" in notes
    df, _ = read(tmp_path, "joined,v\n2024-01-05,1\n2024-02-06,2\n")
    assert pd.api.types.is_datetime64_any_dtype(df["joined"])
    df, _ = read(tmp_path, "date,v\n2024-01-05,1\n2024-02-06,2\n")
    assert list(df["date"].dt.month) == [1, 2]


def test_a_dash_in_a_text_column_is_said(tmp_path):
    df, notes = read(tmp_path, "id,grade\n1,A\n2,-\n3,B\n")
    assert df["grade"].isna().sum() == 1 and "grade: 1 value written as a dash" in notes


def test_blank_columns_rows_and_spaces(tmp_path):
    df, notes = read(tmp_path, " Name ,,Marks,\nRavi ,,40,\n,,,\n Asha,,50,\n")
    assert list(df.columns) == ["Name", "Marks"] and list(df["Name"]) == ["Ravi", "Asha"] and "empty" in notes


def test_encodings(tmp_path):
    for enc in ("latin-1", "utf-16", "utf-8-sig"):
        df, _ = read(tmp_path, "ville,prix\ncafé,3\nété,4\n", encoding=enc)
        assert list(df["ville"]) == ["café", "été"] and list(df["prix"]) == [3, 4], enc


def test_excel_title_and_sheets(tmp_path):
    p = tmp_path / "m.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame([["Marks 2024", None, None], [None, None, None], ["Name", "Maths", "Fee"], ["Asha", 81, "₹500"], ["Ravi", 72, "₹700"]]).to_excel(w, sheet_name="Sem 1", header=False, index=False)
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="Sem 2", index=False)
    notes = []
    df = data_engine.read_file(p, notes)
    assert list(df.columns) == ["Name", "Maths", "Fee"] and list(df["Fee"]) == [500, 700] and list(df["Maths"]) == [81, 72]
    assert "Sem 2" in " ".join(notes)


def test_the_notes_reach_the_person(client):
    r = client.post("/api/datasets/upload", files={"file": ("zmessy.csv", "dept,fee\nCSE,₹100\nECE,₹200\nTotal,₹300\n".encode(), "text/csv")}).json()
    try:
        notes = client.get(f"/api/datasets/{r['id']}").json()["profile"]["read_notes"]
        assert r["rows"] == 2 and any("fee" in n for n in notes) and any("Total" in n for n in notes)
    finally:
        client.delete(f"/api/datasets/{r['id']}")


def test_every_sheet_becomes_a_dataset_and_they_can_be_joined(client, tmp_path):
    p = tmp_path / "zshop.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"product_id": [1, 2], "category": ["Toys", "Books"], "unit_price": [10.5, 20.5]}).to_excel(w, sheet_name="zItems", index=False)
        pd.DataFrame({"order_id": [1, 2, 3], "product_id": [1, 1, 2], "quantity": [1, 2, 4]}).to_excel(w, sheet_name="zSold", index=False)
        pd.DataFrame().to_excel(w, sheet_name="Notes", index=False)
        pd.DataFrame({"x": [1, 2], "y": [3, 4]}).to_excel(w, sheet_name="Sheet4", index=False)
    r = client.post("/api/datasets/upload", files={"file": ("zshop.xlsx", p.read_bytes(), "application/octet-stream")}).json()
    made = [r, *r["others"]]
    try:
        assert {d["table_name"] for d in made} == {"zitems", "zsold", "zshop_sheet4"} and r["table_name"] == "zsold"
        out = client.post("/api/autopilot/message", json={"text": "revenue by category", "model": "builtin", "dataset_id": r["id"]}).text
        assert "zsold and zitems, joined" in out and "82" in out  # 4 x 20.5
    finally:
        for d in made:
            client.delete(f"/api/datasets/{d['id']}")


def test_a_saved_result_is_kept_as_it_is(tmp_path):
    p = tmp_path / "r.parquet"
    pd.DataFrame({"dept": ["CSE", "ECE", "Total"], "n": [1, 2, 3], "mark": ["-", "5", "6"]}).to_parquet(p)
    notes = []
    df = data_engine.read_file(p, notes)
    assert len(df) == 3 and list(df["mark"]) == ["-", "5", "6"] and not notes
