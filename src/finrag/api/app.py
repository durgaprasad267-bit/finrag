import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from finrag.agent.agent import available_reports, run_agent
from finrag.index.add import add_company
from finrag.ingest.companies import find_company, load_companies
from finrag.retrieve.rerank import load_reranker
from finrag.retrieve.search import MODEL_NAME, load_index
from finrag.verify import check_answer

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
    yield
    state.clear()

app = FastAPI(title="FinRAG", lifespan=lifespan)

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
    """List the companies and fiscal years we have."""
    return available_reports(state["index"])

@app.post("/ask")
def ask(body: Question):
    """Answer one question, check it, and show which reports were searched."""
    try:
        answer, steps = run_agent(state["client"], state["index"], state["reranker"],
                                  body.question, max_turns=20)
    except anthropic.APIError:
        raise HTTPException(status_code=502, detail="The AI service had a problem. Please try again.")
    searches = [args for name, args, _ in steps if name == "search_reports"]
    return {"answer": answer, "html": markdown.render(answer), "searches": searches,
            "check": check_answer(answer, steps)}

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
def add(body: NewCompany, background: BackgroundTasks):
    """Start adding a company. The page checks /job to see when it is ready."""
    company = state["found"].get(body.ticker)
    if company is None:
        raise HTTPException(status_code=404, detail="Search for the company first.")
    if body.ticker in available_reports(state["index"]):
        raise HTTPException(status_code=409, detail="We already have that company.")
    if not adding.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another company is being added. Please wait.")
    state["job"] = {"status": "working", "message": f"Adding {company['name']}. This can take a few minutes..."}
    background.add_task(add_job, company)
    return state["job"]

@app.get("/job")
def job():
    """Say how the newest add job is going."""
    return state["job"]
