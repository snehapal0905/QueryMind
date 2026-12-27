"""Everyday English and Hinglish questions with gold SQL, written before the parser was run on them.

    python eval/make_accuracy_set.py     # writes accuracy_dev.json, accuracy_locked.json, data/student_marks.csv

dev    : may be used to find and fix problems.
locked : only for scoring. Do not read its failures and then fix them; write a new set instead.

Each entry is (id, language, question, gold SQL). A gold row's first value is the answer; the rest must appear too.
Gold SQL of None means the data cannot answer it, so a good reply says so instead of giving a number.
"""
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
REV = "quantity*unit_price*(1-discount)"
R, C, S = "retail_sales", "customer_churn", "student_marks"


def top(col, table, by, where="", asc=False):
    return f"SELECT {col} FROM {table} {'WHERE ' + where if where else ''} GROUP BY 1 ORDER BY {by} {'ASC' if asc else 'DESC'} LIMIT 1"


def one(expr, table, where="", digits=0):
    return f"SELECT ROUND({expr}, {digits}) FROM {table}" + (f" WHERE {where}" if where else "")


DEV = [
    ("d01", "en", "whats our total sales", one(f"SUM({REV})", R)),
    ("d02", "en", "which category makes us the most money", top("product_category", R, f"SUM({REV})")),
    ("d03", "en", "how much did we sell in march 2024", one(f"SUM({REV})", R, "strftime(order_date,'%Y-%m')='2024-03'")),
    ("d04", "en", "do people use UPI or Card more?", top("payment_method", R, "COUNT(*)", "payment_method IN ('UPI','Card')")),
    ("d05", "en", "how many orders came from the south", one("COUNT(*)", R, "region='South'")),
    ("d06", "en", "who are our biggest spending customers, just the top one", top("customer_id", R, f"SUM({REV})")),
    ("d07", "en", "average order size in rupees for Premium people", one(f"AVG({REV})", R, "customer_segment='Premium'")),
    ("d08", "en", "how many people left us", one("COUNT(*)", C, "churn='Yes'")),
    ("d09", "en", "which internet service do most customers have", top("internet_service", C, "COUNT(*)")),
    ("d10", "en", "how many customers are still with us", one("COUNT(*)", C, "churn='No'")),
    ("d11", "en", "what is the avg bill per month for women", one("AVG(monthly_charges)", C, "gender='Female'", 2)),
    ("d12", "en", "are men or women more likely to churn", top("gender", C, "AVG(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)")),
    ("d13", "en", "who got the highest marks in maths", 'SELECT "Student Name" FROM student_marks ORDER BY "Maths Marks" DESC LIMIT 1'),
    ("d14", "en", "how many students failed", one("COUNT(*)", S, "Result='Fail'")),
    ("d15", "en", "average attendance of section B", one('AVG("Attendance %")', S, "Section='B'", 1)),
    ("d16", "hi", "sabse zyada bikri kaunse region me hui", top("region", R, f"SUM({REV})")),
    ("d17", "hi", "total kitne orders hai", one("COUNT(*)", R)),
    ("d18", "hi", "2023 me kitni kamai hui", one(f"SUM({REV})", R, "year(order_date)=2023")),
    ("d19", "hi", "sabse kam kamai kis category se hoti hai", top("product_category", R, f"SUM({REV})", asc=True)),
    ("d20", "hi", "UPI se kitne log payment karte hai", one("COUNT(DISTINCT customer_id)", R, "payment_method='UPI'")),
    ("d21", "hi", "electronics ka average price kya hai", one("AVG(unit_price)", R, "product_category='Electronics'", 2)),
    ("d22", "hi", "kitne customer chhod ke chale gaye", one("COUNT(*)", C, "churn='Yes'")),
    ("d23", "hi", "fiber wale customers ka average monthly charge batao", one("AVG(monthly_charges)", C, "internet_service='Fiber'", 2)),
    ("d24", "hi", "kaunse contract wale sabse zyada chhodte hai", top("contract", C, "AVG(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)")),
    ("d25", "hi", "kitne bachche fail hue", one("COUNT(*)", S, "Result='Fail'")),
    ("d26", "hi", "science me sabse zyada number kiske aaye", 'SELECT "Student Name" FROM student_marks ORDER BY "Science Marks" DESC LIMIT 1'),
    ("d27", "typo", "wich regoin has highst revenue", top("region", R, f"SUM({REV})")),
    ("d28", "typo", "averge monthly chrges by contrct, highest one", top("contract", C, "AVG(monthly_charges)")),
    ("d29", "none", "what is our profit margin by region", None),
    ("d30", "none", "which salesperson performed best", None),
]

LOCKED = [
    ("k01", "en", "how much money did we make in 2024", one(f"SUM({REV})", R, "year(order_date)=2024")),
    ("k02", "en", "what sells the least, by units", top("product_category", R, "SUM(quantity)", asc=True)),
    ("k03", "en", "how many orders were paid in cash", one("COUNT(*)", R, "payment_method='Cash'")),
    ("k04", "en", "which month of 2023 was the slowest for sales", top("strftime(order_date,'%Y-%m')", R, f"SUM({REV})", "year(order_date)=2023", True)),
    ("k05", "en", "typical discount on Furniture", one("AVG(discount)", R, "product_category='Furniture'", 3)),
    ("k06", "en", "where do our Budget customers mostly buy from, which region", top("region", R, "COUNT(*)", "customer_segment='Budget'")),
    ("k07", "en", "count of orders above 1000 rupees", one("COUNT(*)", R, f"{REV}>1000")),
    ("k08", "en", "how many customers don't have internet", one("COUNT(*)", C, "internet_service='No internet'")),
    ("k09", "en", "what do customers on a two year contract pay per month on average", one("AVG(monthly_charges)", C, "contract='Two year'", 2)),
    ("k10", "en", "what percent of customers are senior citizens", one("100.0*AVG(senior_citizen)", C, "", 1)),
    ("k11", "en", "longest time anyone has stayed with us in months", one("MAX(tenure_months)", C)),
    ("k12", "en", "which section has the best english marks on average", top("Section", S, 'AVG("English Marks")')),
    ("k13", "en", "how many girls are there", one("COUNT(*)", S, "Gender='Female'")),
    ("k14", "en", "students with attendance below 75", one("COUNT(*)", S, '"Attendance %"<75')),
    ("k15", "en", "what is the pass percentage", one("100.0*AVG(CASE WHEN Result='Pass' THEN 1 ELSE 0 END)", S, "", 1)),
    ("k16", "hi", "west region ki total sale kitni hai", one(f"SUM({REV})", R, "region='West'")),
    ("k17", "hi", "sabse zyada kaunsa payment method use hota hai", top("payment_method", R, "COUNT(*)", "payment_method IS NOT NULL")),
    ("k18", "hi", "2024 me kitne order aaye", one("COUNT(*)", R, "year(order_date)=2024")),
    ("k19", "hi", "kaunsi category me sabse zyada discount milta hai", top("product_category", R, "AVG(discount)")),
    ("k20", "hi", "kitne alag alag customers hai", one("COUNT(DISTINCT customer_id)", R)),
    ("k21", "hi", "ek order ki average value kitni hai", one(f"AVG({REV})", R)),
    ("k22", "hi", "DSL walo me se kitne chale gaye", one("COUNT(*)", C, "internet_service='DSL' AND churn='Yes'")),
    ("k23", "hi", "sabse mehnga monthly charge kitna hai", one("MAX(monthly_charges)", C, "", 2)),
    ("k24", "hi", "jin customers ne 3 se zyada ticket uthaye wo kitne hai", one("COUNT(*)", C, "support_tickets>3")),
    ("k25", "hi", "section A ke maths ke average number", one('AVG("Maths Marks")', S, "Section='A'", 1)),
    ("k26", "hi", "kis section me sabse zyada bachche fail hue", top("Section", S, "COUNT(*)", "Result='Fail'")),
    ("k27", "typo", "totl revenu by regin, top one", top("region", R, f"SUM({REV})")),
    ("k28", "typo", "how mny custmers have chruned", one("COUNT(*)", C, "churn='Yes'")),
    ("k29", "none", "how many orders were returned", None),
    ("k30", "none", "what is the average salary of our customers", None),
]


def students():
    rnd = random.Random(7)
    first = "Aarav Priya Rohan Ananya Kabir Diya Arjun Isha Vivaan Meera Aditya Kavya Rahul Nisha Karan Pooja Dev Riya Yash Tara".split()
    last = "Sharma Verma Iyer Khan Das Patel Singh Nair Roy Gupta".split()
    names = [f"{a} {b}" for a in first for b in last]
    rnd.shuffle(names)
    rows = []
    for i, name in enumerate(names[:160]):
        section, base = rnd.choice("ABC"), rnd.gauss(61, 15)
        marks = [min(99, max(8, round(base + rnd.gauss(0, 9)))) for _ in range(3)]
        rows.append([101 + i, name, rnd.choice(["Male", "Female"]), section, *marks,
                     round(min(100, max(40, rnd.gauss(79, 11))), 1), "Fail" if min(marks) < 33 else "Pass"])
    # Single winners, so "who came first" has one right answer.
    for col, score, row in ((4, 100, 17), (5, 100, 88), (6, 100, 131)):
        rows[row][col], rows[row][8] = score, "Fail" if min(rows[row][4:7]) < 33 else "Pass"
    return ["Roll No", "Student Name", "Gender", "Section", "Maths Marks", "Science Marks", "English Marks", "Attendance %", "Result"], rows


if __name__ == "__main__":
    header, rows = students()
    (HERE / "data").mkdir(exist_ok=True)
    with open(HERE / "data" / "student_marks.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    for name, items in (("dev", DEV), ("locked", LOCKED)):
        out = [{"id": i, "kind": k, "question": q, "gold": g} for i, k, q, g in items]
        (HERE / f"accuracy_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
