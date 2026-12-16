import re
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright


WIKI_URL = "https://helldivers.wiki.gg/wiki/Stratagems"
STRATAGEM_CODE_SELECTOR = "span.Stratagemcodeicon, span.stratcode"
MISSION_CATEGORY_KEYWORDS = ("mission",)
BROWSER_CANDIDATES = [
    Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
    Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
    Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe"),
]


def is_mission_strategem_category(category):
    if not category:
        return False
    normalized = category.strip().casefold()
    return "mission" in normalized and "stratagem" in normalized


def extract_table_category(table):
    details = table.find_parent("details")
    if details:
        summary = details.find("summary")
        if summary:
            return summary.get_text(" ", strip=True)
    return ""


def extract_strategem_entries_from_html(html_text):
    """Parse stratagem names, categories, and directional codes from wiki table HTML."""
    direction_map = {"LEFT": "1", "UP": "2", "RIGHT": "3", "DOWN": "4"}
    soup = BeautifulSoup(html_text, "html.parser")
    tables = soup.find_all("table", class_="wikitable")
    if not tables:
        raise RuntimeError("No wiki tables with class 'wikitable' were found.")

    entries = []
    seen = set()
    for table in tables:
        category = extract_table_category(table)
        for row in table.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if len(cells) < 2:
                continue

            code_cell = None
            name_cell = None
            for index, cell in enumerate(cells):
                if cell.select_one(STRATAGEM_CODE_SELECTOR):
                    code_cell = cell
                    if index > 0:
                        name_cell = cells[index - 1]
                    break

            if not code_cell or not name_cell:
                continue

            name = name_cell.get_text(" ", strip=True)
            arrow_imgs = code_cell.find_all("img")
            if (
                not name
                or not arrow_imgs
                or len(name) > 40
                or any(token in name for token in ["Cooldown", "Cost", "Uses"])
            ):
                continue

            code_parts = []
            for img in arrow_imgs:
                match = re.search(r"Arrow\s+(\w+)", img.get("alt", ""), re.I)
                if match:
                    mapped = direction_map.get(match.group(1).upper())
                    if mapped:
                        code_parts.append(mapped)

            code = "".join(code_parts)
            if code and (name, code) not in seen:
                seen.add((name, code))
                entries.append({
                    "Index": len(entries) + 1,
                    "Category": category,
                    "Name": name,
                    "Code": code,
                })

    if not entries:
        raise RuntimeError("Wiki responded, but no strategem entries could be parsed.")

    return entries


def find_browser_executable():
    for candidate in BROWSER_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    return None


def fetch_strategems_via_browser(timeout=120):
    """Fetch strategem data through a real browser when requests is blocked."""
    browser_path = find_browser_executable()
    if not browser_path:
        raise RuntimeError("No supported Edge/Chrome executable was found for browser fallback.")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=browser_path,
            headless=False,
        )
        try:
            page = browser.new_page()
            response = page.goto(
                WIKI_URL,
                wait_until="domcontentloaded",
                timeout=timeout * 1000,
            )

            page.wait_for_timeout(3000)
            page.wait_for_selector(
                STRATAGEM_CODE_SELECTOR,
                state="attached",
                timeout=30000,
            )
            entries = extract_strategem_entries_from_html(page.content())
            headers = response.all_headers() if response else {}

            return {
                "ok": True,
                "title": page.title(),
                "url": page.url,
                "lastModified": headers.get("last-modified"),
                "entryCount": len(entries),
                "entries": entries,
                "source": "playwright",
                "browser": browser_path,
            }
        finally:
            browser.close()
