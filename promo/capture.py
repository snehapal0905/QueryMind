"""Take phone-sized screenshots of the running app for the reels.

    querymind serve --port 8010        (use an empty STORAGE_DIR so no private data is shown)
    python promo/capture.py http://localhost:8010
"""
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8010"
HERE = Path(__file__).parent
DATA = HERE.parent / "datasets" / "sample_data"

for _ in range(40):
    try:
        httpx.get(BASE + "/api/health", timeout=2)
        break
    except httpx.HTTPError:
        time.sleep(1)
httpx.put(BASE + "/api/preferences", json={"ready": True, "role": "student"})  # skip the welcome questions
if not httpx.get(BASE + "/api/datasets", timeout=20).json():
    for name in ("customer_churn.csv", "retail_sales.csv"):
        httpx.post(f"{BASE}/api/datasets/samples/{name}", timeout=60).raise_for_status()

with sync_playwright() as p:
    try:
        browser = p.chromium.launch()
    except Exception:
        browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 480, "height": 720}, device_scale_factor=2)
    page.set_default_timeout(45_000)
    # The composer and menus are hidden so a small frame shows the answer itself.
    clean = ".sticky.bottom-0, main > div:first-child, aside { display: none !important }"

    def ask(question, name):
        page.goto(BASE + "/agent")
        page.wait_for_selector("textarea")
        page.select_option("select[aria-label=Model]", "builtin")
        page.fill("textarea", question)
        page.keyboard.press("Enter")
        page.wait_for_selector("text=Working")
        page.wait_for_selector("text=Working", state="detached")
        page.wait_for_timeout(1500)
        page.add_style_tag(content=clean)
        page.locator("div.space-y-4").first.screenshot(path=HERE / "shots" / f"{name}.png")

    ask("Which region has the highest revenue?", "ask")
    ask("What percentage of total revenue comes from the West region?", "share")
    ask("Check my data for problems", "quality")
    ask("customer churn ka project bana do", "project")
    ask("customer churn: which customers are likely to leave?", "risk")

    churn = next(d["id"] for d in httpx.get(BASE + "/api/datasets").json() if d["file_name"] == "customer_churn.csv")
    page.evaluate("id => localStorage.setItem('qm.dataset', id)", churn)
    page.goto(BASE + "/practice")
    page.wait_for_selector("article textarea")
    page.locator("article textarea").fill("SELECT COUNT(*) FROM customer_churn\nWHERE churn = 'Yes'")
    page.click("button:has-text('Check')")
    page.wait_for_selector("text=Correct!")
    page.wait_for_timeout(500)
    page.locator("article").screenshot(path=HERE / "shots" / "practice.png")

    page.goto(BASE + "/models")
    page.locator("label:has-text('Dataset') select").select_option(label="customer_churn.csv")
    page.locator("fieldset label:has-text('tenure_months')").wait_for()
    page.click("text=Train and save")
    page.wait_for_selector("text=Comparing models")
    page.wait_for_selector("text=Comparing models", state="detached")
    page.locator("label:has-text('tenure_months') input[type=number]").fill("2")
    page.click("button:text-is('Predict')")
    page.wait_for_selector("dl")
    page.wait_for_timeout(1200)
    page.locator(".card:has-text('What drives churn')").last.screenshot(path=HERE / "shots" / "drivers.png")
    page.locator(".card:has-text('Try one example')").last.screenshot(path=HERE / "shots" / "predict.png")

    page.goto(BASE + "/connect")
    page.wait_for_selector("text=run_sql")
    page.locator("ul.card").screenshot(path=HERE / "shots" / "tools.png")
    browser.close()
print("saved", sorted(f.name for f in (HERE / "shots").iterdir()))
