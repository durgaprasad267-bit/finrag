"""Start FinRAG on this computer, with no internet and no API credit.

    .venv/bin/python local/run.py              start the web page
    .venv/bin/python local/run.py --test       ask one question in the Terminal instead

Press Ctrl+C to stop. That also closes the model and gives its memory back.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "finrag-tuned"
MODEL_FILE = ROOT / "models" / "finrag-tuned-q4.gguf"
OLLAMA_PORT, WEB_PORT = 11435, 8000       # our own Ollama, so the Ollama app's settings don't matter
OLLAMA = f"http://127.0.0.1:{OLLAMA_PORT}"
TEST_QUESTION = "How fast did Apple's total net sales grow in fiscal 2026?"

# Settings that keep the model small enough for 8 GB of memory
SAVE_MEMORY = {
    "OLLAMA_HOST": f"127.0.0.1:{OLLAMA_PORT}",
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",       # store the model's working notes in 8 bits, not 16
    "OLLAMA_NUM_PARALLEL": "1",           # one question at a time
    "OLLAMA_MAX_LOADED_MODELS": "1",
    "OLLAMA_KEEP_ALIVE": "30m",
    "LLAMA_ARG_CACHE_RAM": "0",           # don't keep old conversations in memory
    "LLAMA_ARG_CTX_CHECKPOINTS": "4",
}


def stop(message):
    sys.exit("❌ " + message)


def call(path, body=None, timeout=600):
    """Send one request to Ollama and return its reply."""
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(OLLAMA + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def port_in_use(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_ollama():
    """Find the Ollama program, even if its command was never installed."""
    app = "/Applications/Ollama.app/Contents/Resources/ollama"
    found = shutil.which("ollama") or (app if os.path.exists(app) else None)
    return found or stop("Ollama isn't installed. Get it from https://ollama.com/download")


def start_ollama(program):
    """Start our own Ollama and wait until it answers."""
    log = open(ROOT / "local" / "ollama.log", "w")
    server = subprocess.Popen([program, "serve"], env={**os.environ, **SAVE_MEMORY}, stdout=log, stderr=log)
    for _ in range(60):
        if server.poll() is not None:
            break
        try:
            call("/api/version", timeout=2)
            return server
        except OSError:
            time.sleep(0.5)
    server.terminate()
    stop("Ollama did not start. Send Claude the last lines of local/ollama.log")


def check_setup():
    for name in ("bge-small-en-v1.5", "bge-reranker-base"):
        if not (ROOT / "models" / name).exists():
            stop("Setup isn't finished. Run this first, with internet: bash local/setup.sh")


def add_model(program):
    """Give our model file to Ollama. This is only needed the first time."""
    names = [m["name"].split(":")[0] for m in call("/api/tags")["models"]]
    if MODEL in names:
        return
    if not MODEL_FILE.exists():
        stop(f"The model file is missing. Put finrag-tuned-q4.gguf in {MODEL_FILE.parent}")
    if MODEL_FILE.stat().st_size < 2_500_000_000:
        stop("The model file is too small, so its download probably stopped early. Download it again.")
    print("Adding your fine-tuned model to Ollama (only the first time)...")
    subprocess.run([program, "create", MODEL, "-f", str(ROOT / "local" / "Modelfile")],
                   env={**os.environ, **SAVE_MEMORY}, check=True)


def load_model():
    """Load the model, then say how big it is and where it runs."""
    print("Loading your model...")
    start = time.time()
    call("/api/generate", {"model": MODEL})
    m = next(m for m in call("/api/ps")["models"] if m["name"].startswith(MODEL))
    on_gpu = 100 * m.get("size_vram", 0) / m["size"]
    print(f"   {m['size'] / 1e9:.1f} GB, {on_gpu:.0f}% on the graphics chip, "
          f"desk size {m.get('context_length')}, {time.time() - start:.0f} seconds")


def ask_one_question():
    """Ask one question here in the Terminal, with timings."""
    import anthropic
    from finrag.agent.agent import local_settings, run_agent
    from finrag.retrieve.rerank import load_reranker
    from finrag.retrieve.search import load_index
    print("Loading the reports and the search models...")
    index, reranker = load_index(), load_reranker(half=True)
    client = anthropic.Anthropic(base_url=OLLAMA, api_key="local", timeout=900, max_retries=0)
    print("\nQuestion:", TEST_QUESTION)
    start = time.time()
    answer, steps = run_agent(client, index, reranker, TEST_QUESTION, settings=local_settings(MODEL))
    for name, args, _ in steps:
        print("   tool:", name, args)
    print("\n" + answer + f"\n\n{time.time() - start:.0f} seconds")


def start_web_page():
    """Start the web app, and open the page once it answers."""
    import uvicorn

    def open_when_ready():
        for _ in range(300):
            if port_in_use(WEB_PORT):
                print(f"\n✅ FinRAG is ready at http://127.0.0.1:{WEB_PORT}   (Ctrl+C stops it)\n")
                webbrowser.open(f"http://127.0.0.1:{WEB_PORT}")
                return
            time.sleep(1)

    print("Loading the reports and the search models...")
    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("finrag.api.app:app", host="127.0.0.1", port=WEB_PORT, log_level="warning")


def prepare():
    """Work from the project folder, stay offline, and use the local model."""
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update({
        "HF_HUB_OFFLINE": "1",            # never go online for the search models
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TRANSFORMERS_VERBOSITY": "error",
        "FINRAG_LOCAL_MODEL": MODEL,
        "FINRAG_LOCAL_SERVER": OLLAMA,
        "TOKENIZERS_PARALLELISM": "false",
    })
    check_setup()


def warn_if_cut():
    """Ollama cuts long requests short without an error, so look for that in its log."""
    cut = (ROOT / "local" / "ollama.log").read_text(errors="replace").count("truncating input prompt")
    if cut:
        print(f"⚠️ {cut} requests were too long and were cut short. Tell Claude.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="ask one question in the Terminal")
    test = parser.parse_args().test

    prepare()
    for port in (OLLAMA_PORT,) if test else (OLLAMA_PORT, WEB_PORT):
        if port_in_use(port):
            stop(f"Port {port} is busy. FinRAG may already be running in another Terminal window.")

    program = find_ollama()
    server = start_ollama(program)
    try:
        add_model(program)
        load_model()
        ask_one_question() if test else start_web_page()
        warn_if_cut()
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        server.wait(timeout=20)
        print("FinRAG has stopped.")


if __name__ == "__main__":
    main()
