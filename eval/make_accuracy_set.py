"""Everyday English and Hinglish questions with gold SQL, written before the parser was run on them.

    python eval/make_accuracy_set.py     # writes accuracy_dev.json, accuracy_dev2.json, accuracy_dev3.json, accuracy_locked.json, data/student_marks.csv

dev, dev2, dev3 : may be used to find and fix problems.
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

# Second tuning set, written after the first round of fixes and before the parser was run on it.
DEV2 = [
    ("e01", "en", "which region has the second highest sales", f"SELECT region FROM {R} GROUP BY 1 ORDER BY SUM({REV}) DESC LIMIT 1 OFFSET 1"),
    ("e02", "en", "how many different customers bought something in 2024", one("COUNT(DISTINCT customer_id)", R, "year(order_date)=2024")),
    ("e03", "en", "what was our best month", top("strftime(order_date,'%Y-%m')", R, f"SUM({REV})")),
    ("e04", "en", "how much more did we sell in 2024 than in 2023", f"SELECT ROUND(SUM(CASE WHEN year(order_date)=2024 THEN {REV} ELSE -({REV}) END), 0) FROM {R} WHERE year(order_date) IN (2023, 2024)"),
    ("e05", "en", "what's the biggest single order we ever got", one(f"MAX({REV})", R, digits=2)),
    ("e06", "en", "how many orders had no discount", one("COUNT(*)", R, "discount=0")),
    ("e07", "en", "average number of items per order", one("AVG(quantity)", R, digits=2)),
    ("e08", "en", "which payment method is least popular", top("payment_method", R, "COUNT(*)", "payment_method IS NOT NULL", asc=True)),
    ("e09", "en", "sales in the north for electronics only", one(f"SUM({REV})", R, "region='North' AND product_category='Electronics'")),
    ("e10", "en", "how many orders did we get on weekends", one("COUNT(*)", R, "dayofweek(order_date) IN (0,6)")),
    ("e11", "en", "how many customers ordered more than 10 times", f"SELECT COUNT(*) FROM (SELECT customer_id FROM {R} GROUP BY 1 HAVING COUNT(*)>10)"),
    ("e12", "en", "what percent of orders are paid by cash", one("100.0*COUNT(*) FILTER (WHERE payment_method='Cash')/COUNT(*)", R, digits=1)),
    ("e13", "en", "how long do customers usually stay with us", one("AVG(tenure_months)", C, digits=1)),
    ("e14", "en", "how many senior citizens left", one("COUNT(*)", C, "senior_citizen=1 AND churn='Yes'")),
    ("e15", "en", "how many customers don't have internet", one("COUNT(*)", C, "internet_service='No internet'")),
    ("e16", "en", "which contract has the fewest customers", top("contract", C, "COUNT(*)", asc=True)),
    ("e17", "en", "average monthly charges of people who stayed", one("AVG(monthly_charges)", C, "churn='No'", 2)),
    ("e18", "en", "do people who leave pay more than people who stay", "SELECT CASE WHEN churn='Yes' THEN 'Yes' ELSE 'No' END FROM customer_churn GROUP BY 1 ORDER BY AVG(monthly_charges) DESC LIMIT 1"),
    ("e19", "en", "how many students scored above 90 in maths", one("COUNT(*)", S, '"Maths Marks">90')),
    ("e20", "en", "who has the second lowest attendance", 'SELECT "Student Name" FROM student_marks ORDER BY "Attendance %" ASC LIMIT 1 OFFSET 1'),
    ("e21", "en", "which section has the best attendance", top("Section", S, 'AVG("Attendance %")')),
    ("e22", "en", "how many students passed with less than 75 attendance", one("COUNT(*)", S, "Result='Pass' AND \"Attendance %\"<75")),
    ("e23", "en", "class average in english", one('AVG("English Marks")', S, digits=2)),
    ("e24", "en", "are girls doing better than boys in science", top("Gender", S, 'AVG("Science Marks")')),
    ("e25", "hi", "sabse mehnga order kitne ka tha", one(f"MAX({REV})", R, digits=2)),
    ("e26", "hi", "west aur east me se kaha zyada bikri hui", top("region", R, f"SUM({REV})", "region IN ('West','East')")),
    ("e27", "hi", "2024 me kitne orders aaye", one("COUNT(*)", R, "year(order_date)=2024")),
    ("e28", "hi", "cash se kitna paisa aaya", one(f"SUM({REV})", R, "payment_method='Cash'")),
    ("e29", "hi", "sabse kam attendance kiski hai", 'SELECT "Student Name" FROM student_marks ORDER BY "Attendance %" ASC LIMIT 1'),
    ("e30", "hi", "kitni ladkiya pass hui", one("COUNT(*)", S, "Gender='Female' AND Result='Pass'")),
    ("e31", "hi", "jo customer chale gaye unka average tenure kya tha", one("AVG(tenure_months)", C, "churn='Yes'", 1)),
    ("e32", "hi", "section C ke kitne bachche hai", one("COUNT(*)", S, "Section='C'")),
    ("e33", "typo", "how many custmers have a two yaer contract", one("COUNT(*)", C, "contract='Two year'")),
    ("e34", "typo", "totl sales of eletronics in 2023", one(f"SUM({REV})", R, "product_category='Electronics' AND year(order_date)=2023")),
    ("e35", "typo", "avrage scince marks of boys", one('AVG("Science Marks")', S, "Gender='Male'", 2)),
    ("e36", "none", "which city has the most sales", None),
    ("e37", "none", "how many orders were delivered late", None),
    ("e38", "none", "what is the average age of our customers", None),
    ("e39", "none", "which teacher has the best results", None),
    ("e40", "none", "sales in december 2026", None),
]


# Third tuning set: chatty wording the data can answer, to find warnings on right answers. Written before it was run.
DEV3 = [
    ("f01", "en", "hey can you quickly tell me the overall revenue we generated", one(f"SUM({REV})", R)),
    ("f02", "en", "roughly how many orders did we receive altogether", one("COUNT(*)", R)),
    ("f03", "en", "which area brings in the least revenue", top("region", R, f"SUM({REV})", asc=True)),
    ("f04", "en", "what's the usual price of a clothing item", one("AVG(unit_price)", R, "product_category='Clothing'", 2)),
    ("f05", "en", "how popular is UPI, i mean how many orders used it", one("COUNT(*)", R, "payment_method='UPI'")),
    ("f06", "en", "tell me which type of customer spends the most overall", top("customer_segment", R, f"SUM({REV})")),
    ("f07", "en", "how did we do in june 2024 in terms of sales", one(f"SUM({REV})", R, "strftime(order_date,'%Y-%m')='2024-06'")),
    ("f08", "en", "which quarter was strongest in 2023", top("strftime(date_trunc('quarter',order_date),'%Y-%m-%d')", R, f"SUM({REV})", "year(order_date)=2023")),
    ("f09", "en", "give me the number of orders placed by budget shoppers", one("COUNT(*)", R, "customer_segment='Budget'")),
    ("f10", "en", "sales not including groceries please", one(f"SUM({REV})", R, "product_category<>'Groceries'")),
    ("f11", "en", "what kind of products do people buy most often", top("product_category", R, "COUNT(*)")),
    ("f12", "en", "how big was the average discount in the east", one("AVG(discount)", R, "region='East'", 3)),
    ("f13", "en", "how many units of electronics went out in 2024", one("SUM(quantity)", R, "product_category='Electronics' AND year(order_date)=2024")),
    ("f14", "en", "which month had the lowest number of orders", top("strftime(order_date,'%Y-%m')", R, "COUNT(*)", asc=True)),
    ("f15", "en", "how many subscribers do we currently have on fiber", one("COUNT(*)", C, "internet_service='Fiber'")),
    ("f16", "en", "what does a typical customer pay each month", one("AVG(monthly_charges)", C, digits=2)),
    ("f17", "en", "what share of customers churned", one("100.0*AVG(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)", C, digits=1)),
    ("f18", "en", "which group complains more, men or women, going by support tickets", top("gender", C, "AVG(support_tickets)")),
    ("f19", "en", "how many people are on a one year plan", one("COUNT(*)", C, "contract='One year'")),
    ("f20", "en", "what is the longest time any customer has been with us in months", one("MAX(tenure_months)", C)),
    ("f21", "en", "customers who never raised a support ticket, how many are there", one("COUNT(*)", C, "support_tickets=0")),
    ("f22", "en", "what's the churn like for month-to-month folks", one("100.0*AVG(CASE WHEN churn='Yes' THEN 1 ELSE 0 END)", C, "contract='Month-to-month'", 1)),
    ("f23", "en", "name the student with the best english score", 'SELECT "Student Name" FROM student_marks ORDER BY "English Marks" DESC LIMIT 1'),
    ("f24", "en", "what percentage of the class passed", one("100.0*AVG(CASE WHEN Result='Pass' THEN 1 ELSE 0 END)", S, digits=1)),
    ("f25", "en", "how many kids are in section A", one("COUNT(*)", S, "Section='A'")),
    ("f26", "en", "which section is weakest in maths", top("Section", S, 'AVG("Maths Marks")', asc=True)),
    ("f27", "en", "how many students got below 40 in english", one("COUNT(*)", S, '"English Marks"<40')),
    ("f28", "en", "how is attendance on average for section B", one('AVG("Attendance %")', S, "Section='B'", 1)),
    ("f29", "hi", "bhai total sales kitni hui abhi tak", one(f"SUM({REV})", R)),
    ("f30", "hi", "sabse zyada kaunsa payment method use hota hai", top("payment_method", R, "COUNT(*)", "payment_method IS NOT NULL")),
    ("f31", "hi", "north region me kitne order aaye the", one("COUNT(*)", R, "region='North'")),
    ("f32", "hi", "ek customer har mahine average kitna deta hai", one("AVG(monthly_charges)", C, digits=2)),
    ("f33", "hi", "section B ka maths me average kitna hai", one('AVG("Maths Marks")', S, "Section='B'", 2)),
    ("f34", "hi", "kitne ladke fail ho gaye", one("COUNT(*)", S, "Gender='Male' AND Result='Fail'")),
    ("f35", "hi", "clothing ki sales 2024 me kitni thi", one(f"SUM({REV})", R, "product_category='Clothing' AND year(order_date)=2024")),
    ("f36", "hi", "kaunsi category sabse kam bikti hai", top("product_category", R, "SUM(quantity)", asc=True)),
    ("f37", "typo", "how mny ordrs were paid with crad", one("COUNT(*)", R, "payment_method='Card'")),
    ("f38", "none", "how much profit did we make on electronics", None),
    ("f39", "none", "which delivery partner is the slowest", None),
    ("f40", "none", "how many students play cricket", None),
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
    for name, items in (("dev", DEV), ("dev2", DEV2), ("dev3", DEV3), ("locked", LOCKED)):
        out = [{"id": i, "kind": k, "question": q, "gold": g} for i, k, q, g in items]
        (HERE / f"accuracy_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
