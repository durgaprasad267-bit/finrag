import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field

from finrag.agent.agent import CLAUDE, available_reports, local_settings, run_agent
from finrag.agent.document import ask_document
from finrag.api import document
from finrag.index.add import add_company
from finrag.ingest.companies import find_company, load_companies, load_companies_offline
from finrag.limits import DailyLimit
from finrag.retrieve.rerank import load_reranker
from finrag.retrieve.search import load_index
from finrag.verify import CHUNK_ID, check_answer, check_pdf_answer, read_evidence

state = {}
# The name of a local model in Ollama. Empty means: use Claude.
LOCAL_MODEL = os.environ.get("FINRAG_LOCAL_MODEL", "")
LOCAL_SERVER = os.environ.get("FINRAG_LOCAL_SERVER", "http://127.0.0.1:11434")
USER_AGENT = os.environ.get("SEC_USER_AGENT", "")
adding = threading.Lock()  # a key that only one "add a company" job can hold
# Turns the answer into HTML. Any HTML inside the answer is shown as plain text.
markdown = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")

@asynccontextmanager
async def lifespan(app):
    """Load the slow things once, when the server starts."""
    state["index"] = load_index()
    if LOCAL_MODEL:
        state["reranker"] = load_reranker(half=True)
        state["companies"] = load_companies_offline(USER_AGENT)
        # The local server speaks the same language as Claude's API, so only the address changes
        state["client"] = anthropic.Anthropic(base_url=LOCAL_SERVER, api_key="local",
                                              timeout=900, max_retries=0)
        state["settings"], state["max_turns"] = local_settings(LOCAL_MODEL), 10
    else:
        state["reranker"] = load_reranker()
        state["companies"] = load_companies(os.environ["SEC_USER_AGENT"])
        state["client"] = anthropic.Anthropic()
        state["settings"], state["max_turns"] = CLAUDE, 20
    document.wipe()                      # in case the last run stopped without cleaning up
    document.session["embedder"] = state["index"]["model"]
    state["found"] = {}
    state["job"] = {"status": "idle", "message": ""}
    state["questions"] = DailyLimit(int(os.environ.get("DAILY_QUESTIONS", 50)),
                                    int(os.environ.get("DAILY_QUESTIONS_PER_VISITOR", 10)), "data/questions_today.json")
    state["additions"] = DailyLimit(5, 3, "data/additions_today.json")
    yield
    document.wipe()
    state.clear()

app = FastAPI(title="FinRAG", lifespan=lifespan)
app.include_router(document.router)      # upload, read and wipe a PDF

def use_one(limit, request):
    """Count one use, or stop with status 429 (too many requests)."""
    if LOCAL_MODEL:         # a local model costs nothing, so there is nothing to protect
        return
    problem = state[limit].take(request.client.host)
    if problem:
        raise HTTPException(status_code=429, detail=problem)

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    pdf: bool = False                    # True: ask the uploaded PDF, not the company reports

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
    pdf = document.ready_document() if body.pdf else None
    use_one("questions", request)
    choices = {"max_turns": state["max_turns"], "settings": state["settings"]}
    try:
        if pdf:
            answer, steps = ask_document(state["client"], pdf["index"], state["reranker"],
                                         body.question, pdf["name"], pdf["pages"], **choices)
        else:
            answer, steps = run_agent(state["client"], state["index"], state["reranker"], body.question, **choices)
    except anthropic.APIError as error:
        print("Model problem:", repr(error))
        raise HTTPException(status_code=502, detail="The local model had a problem. Look at the Terminal window for the reason." if LOCAL_MODEL
                            else "The AI service had a problem. Please try again.")
    return {"answer": answer, "html": markdown.render(answer),
            "check": check_pdf_answer(answer, body.question, steps) if pdf else check_answer(answer, steps),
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
        count = add_company(company, state["index"]["model"], USER_AGENT)
        state["index"] = load_index(model=state["index"]["model"])
        state["job"] = {"status": "done", "message": f"{name} is ready ({count} chunks added)."}
    except Exception as error:
        print("Could not add", name, repr(error))
        state["job"] = {"status": "failed", "message": f"Could not add {name}. It may not file 10-K reports."}
    finally:
        adding.release()

@app.post("/companies", status_code=202)
def add(body: NewCompany, request: Request, background: BackgroundTasks):
    """Start adding a company. The page checks /job to see when it is ready."""
    if not USER_AGENT:
        raise HTTPException(status_code=503, detail="Adding a company needs the internet and SEC_USER_AGENT.")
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
