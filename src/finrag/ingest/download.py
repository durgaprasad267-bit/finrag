import os
import time
import requests

def download_10ks(ticker, cik, user_agent, n=3):
    """Download a company's latest n 10-K reports from EDGAR."""
    headers = {"User-Agent": user_agent}
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]

    folder = f"data/raw/{ticker}"
    os.makedirs(folder, exist_ok=True)

    count = 0
    for i, form in enumerate(recent["form"]):
        if form != "10-K":
            continue
        if count == n:
            break
        count += 1

        year = recent["reportDate"][i][:4]
        path = f"{folder}/{ticker}_{year}.html"
        if os.path.exists(path):
            print("already have", path)
            continue

        acc = recent["accessionNumber"][i].replace("-", "")
        doc = recent["primaryDocument"][i]
        file_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}"
        resp = requests.get(file_url, headers=headers)
        resp.raise_for_status()
        with open(path, "w", encoding="utf-8") as f:
            f.write(resp.text)
        print("saved", path)
        time.sleep(0.5)
