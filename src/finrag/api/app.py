import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from finrag.agent.agent import available_reports, run_agent
from finrag.index.add import add_company
from finrag.ingest.companies import find_company, load_companies
from finrag.limits import DailyLimit
from finrag.retrieve.rerank import load_reranker
from finrag.retrieve.search import MODEL_NAME, load_index
from finrag.verify import CHUNK_ID, check_answer, read_evidence

state = {}
adding = threading.Lock()  # a key that only one "add a company" job can hold
# Turns the answer into HTML. Any HTML inside the answer is shown as plain text.
markdown = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")

@asynccontextmanager
async def lifespan(app):
    """Load the slow things once, when the server starts."""
    state["index"] = load_index()
    state["reranker"] = load_reranker()
    state["embedder"] = SentenceTransformer(MODEL_NAME)
    state["companies"] = load_companies(os.environ["SEC_USER_AGENT"])
    state["client"] = anthropic.Anthropic()
    state["found"] = {}
    state["job"] = {"status": "idle", "message": ""}
    state["questions"] = DailyLimit(int(os.environ.get("DAILY_QUESTIONS", 50)),
                                    int(os.environ.get("DAILY_QUESTIONS_PER_VISITOR", 10)), "data/questions_today.json")
    state["additions"] = DailyLimit(5, 3, "data/additions_today.json")
    yield
    state.clear()

app = FastAPI(title="FinRAG", lifespan=lifespan)

def use_one(limit, request):
    """Count one use, or stop with status 429 (too many requests)."""
    problem = state[limit].take(request.client.host)
    if problem:
        raise HTTPException(status_code=429, detail=problem)

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

class NewCompany(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)

@app.get("/")
def home():
    """Send the web page."""
    return FileResponse(Path(__file__).with_name("index.html"))

@app.get("/companies")
def companies():
    """List the companies we have, with their names and fiscal years."""
    names = {c["ticker"]: c["name"] for c in state["companies"]}
    return [{"ticker": ticker, "name": names.get(ticker, ticker), "years": years}
            for ticker, years in available_reports(state["index"]).items()]

def show_step(name, args, output):
    """Describe one thing the agent did. A search result is long, so only a sum's result is sent."""
    return {"tool": name, **args, "result": output if name == "calculator" else None}

def cited_sources(answer, steps):
    """Return the text of each chunk that the answer cites, so the page can show it."""
    chunks, _ = read_evidence(steps)
    return {id: chunks[id] for id in CHUNK_ID.findall(answer) if id in chunks}

@app.post("/ask")
def ask(body: Question, request: Request):
    """Answer one question, check it, and send the evidence with it."""
    use_one("questions", request)
    try:
        answer, steps = run_agent(state["client"], state["index"], state["reranker"],
                                  body.question, max_turns=20)
    except anthropic.APIError:
        raise HTTPException(status_code=502, detail="The AI service had a problem. Please try again.")
    return {"answer": answer, "html": markdown.render(answer),
            "check": check_answer(answer, steps),
            "sources": cited_sources(answer, steps),
            "steps": [show_step(*step) for step in steps]}

@app.get("/find")
def find(name: str):
    """Suggest companies that match a name, and remember them for the add step."""
    matches = find_company(name, state["companies"])
    for company in matches:
        state["found"][company["ticker"]] = company
    return [{"ticker": c["ticker"], "name": c["name"]} for c in matches]

def add_job(company):
    """Do the slow work after the reply has been sent."""
    name = company["name"]
    try:
        count = add_company(company, state["embedder"], os.environ["SEC_USER_AGENT"])
        state["index"] = load_index()
        state["job"] = {"status": "done", "message": f"{name} is ready ({count} chunks added)."}
    except Exception as error:
        print("Could not add", name, repr(error))
        state["job"] = {"status": "failed", "message": f"Could not add {name}. It may not file 10-K reports."}
    finally:
        adding.release()

@app.post("/companies", status_code=202)
def add(body: NewCompany, request: Request, background: BackgroundTasks):
    """Start adding a company. The page checks /job to see when it is ready."""
    company = state["found"].get(body.ticker)
    if company is None:
        raise HTTPException(status_code=404, detail="Search for the company first.")
    if body.ticker in available_reports(state["index"]):
        raise HTTPException(status_code=409, detail="We already have that company.")
    if not adding.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another company is being added. Please wait.")
    try:
        use_one("additions", request)
    except HTTPException:
        adding.release()
        raise
    state["job"] = {"status": "working", "message": f"Adding {company['name']} now. This can take a few minutes..."}
    background.add_task(add_job, company)
    return state["job"]

@app.get("/job")
def job():
    """Say how the newest add job is going."""
    return state["job"]
