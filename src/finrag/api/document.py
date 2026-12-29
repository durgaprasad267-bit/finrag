import io
import os
import shutil
import threading
import uuid
from pathlib import Path

import pypdfium2 as pdfium
from fastapi import APIRouter, HTTPException, Request, Response
from PIL import Image

from finrag.index.document import index_pdf
from finrag.ingest.pdf import page_picture, pdf_lock

FOLDER = Path("data/session")            # the only place an uploaded PDF is ever saved
MAX_MB = int(os.environ.get("MAX_PDF_MB", 200))
MAX_PAGES = int(os.environ.get("MAX_PDF_PAGES", 1000))
router = APIRouter()
session = {"document": None, "embedder": None}

def wipe():
    """Forget the PDF: its file, its text and its vectors."""
    session["document"] = None           # a reader that is still working sees this and stops
    shutil.rmtree(FOLDER, ignore_errors=True)

def describe(document):
    """What the web page needs to know, without the text itself."""
    if document is None:
        return {"status": "none"}
    return {key: document[key] for key in ("status", "name", "page", "pages", "scanned", "message")}

def read_job(document):
    """Read the PDF in the background, so the page can show how far we are."""
    def on_page(number, total, scanned):
        if session["document"] is not document:
            raise InterruptedError        # it was wiped or replaced
        if total > MAX_PAGES:
            raise ValueError(f"This PDF has {total} pages. The limit is {MAX_PAGES}.")
        document.update(page=number, pages=total, scanned=document["scanned"] + scanned)
    try:
        document["index"] = index_pdf(document["path"], document["name"], session["embedder"], on_page)
        document["status"] = "ready"
    except InterruptedError:
        pass
    except Exception as error:
        problem = str(error) if isinstance(error, ValueError) else "This PDF could not be read. It may be damaged."
        if "password" in str(error).lower():
            problem = "This PDF has a password. Save a copy without one, then try again."
        if not isinstance(error, (ValueError, pdfium.PdfiumError)):
            print("Could not read the PDF:", repr(error))
        document.update(status="failed", message=problem)
        document["path"].unlink(missing_ok=True)

@router.post("/document", status_code=202)
async def upload(name: str, request: Request):
    """Save the PDF piece by piece, then start reading it. It replaces any earlier PDF."""
    wipe()
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / f"{uuid.uuid4().hex}.pdf"
    size = 0
    try:
        with open(path, "wb") as f:
            async for piece in request.stream():
                if size == 0 and b"%PDF-" not in piece[:1024]:
                    raise HTTPException(status_code=415, detail="That file is not a PDF.")
                size += len(piece)
                if size > MAX_MB * 1_000_000:
                    raise HTTPException(status_code=413, detail=f"That PDF is over the limit of {MAX_MB} MB.")
                f.write(piece)
        if size == 0:
            raise HTTPException(status_code=415, detail="That file is empty.")
    except BaseException:                # also when the visitor closes the page halfway
        path.unlink(missing_ok=True)
        raise
    document = {"status": "reading", "name": " ".join(name.split())[:120], "path": path,
                "page": 0, "pages": 0, "scanned": 0, "message": "", "index": None}
    session["document"] = document
    threading.Thread(target=read_job, args=(document,), daemon=True).start()
    return describe(document)

@router.get("/document")
def status():
    """Say how far we are, or that the PDF is ready."""
    return describe(session["document"])

@router.delete("/document")
def forget():
    """The Wipe button."""
    wipe()
    return describe(None)

@router.get("/document/page/{number}")
def picture(number: int):
    """Draw one page, so the reader can compare the text with the real page."""
    document = session["document"]
    if document is None or document["status"] != "ready" or not 1 <= number <= document["pages"]:
        raise HTTPException(status_code=404, detail="That page is not here.")
    with pdf_lock:
        with pdfium.PdfDocument(document["path"]) as pdf:
            image = page_picture(pdf[number - 1], dpi=110)
    file = io.BytesIO()
    Image.fromarray(image[:, :, ::-1] if image.ndim == 3 else image).save(file, "PNG")
    return Response(file.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})

def ready_document():
    """Return the PDF if it can be asked about, or stop with a clear message."""
    document = session["document"]
    if document is None:
        raise HTTPException(status_code=409, detail="Choose a PDF first.")
    if document["status"] != "ready":
        raise HTTPException(status_code=409, detail="The PDF is not ready yet.")
    return document
