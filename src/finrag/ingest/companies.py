import json
import os

import requests

URL = "https://www.sec.gov/files/company_tickers.json"
SAVED = "data/companies.json"     # a copy of the list, for when there is no internet
NICKNAMES = {"google": "alphabet", "facebook": "meta platforms"}

def load_companies(user_agent):
    """Download the SEC's list of companies, with their tickers and CIKs."""
    response = requests.get(URL, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    return [{"ticker": c["ticker"], "cik": str(c["cik_str"]).zfill(10), "name": c["title"]}
            for c in response.json().values()]

def load_companies_offline(user_agent):
    """Use the saved list. Download it first if we don't have the full one and we can."""
    saved = []
    if os.path.exists(SAVED):
        with open(SAVED, encoding="utf-8") as f:
            saved = json.load(f)
    if len(saved) > 1000 or not user_agent:
        return saved
    try:
        companies = load_companies(user_agent)
    except requests.RequestException:       # no internet: carry on with what we have
        return saved
    with open(SAVED, "w", encoding="utf-8") as f:
        json.dump(companies, f)
    return companies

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
