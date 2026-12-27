import requests

URL = "https://www.sec.gov/files/company_tickers.json"
NICKNAMES = {"google": "alphabet", "facebook": "meta platforms"}

def load_companies(user_agent):
    """Download the SEC's list of companies, with their tickers and CIKs."""
    response = requests.get(URL, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    return [{"ticker": c["ticker"], "cik": str(c["cik_str"]).zfill(10), "name": c["title"]}
            for c in response.json().values()]

def find_company(text, companies, limit=5):
    """Return the best matches: exact ticker, then names that start with the text, then the rest."""
    text = text.lower().strip()
    if not text:
        return []
    text = NICKNAMES.get(text, text)
    exact = [c for c in companies if c["ticker"].lower() == text]
    starts = [c for c in companies if c["name"].lower().startswith(text)]
    contains = [c for c in companies if text in c["name"].lower()]
    matches, seen = [], set()
    for c in exact + starts + contains:
        if c["cik"] not in seen:
            seen.add(c["cik"])
            matches.append(c)
    return matches[:limit]
