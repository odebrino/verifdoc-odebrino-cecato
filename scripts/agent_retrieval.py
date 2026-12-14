"""Use the measured retrieval index from the agent's separate environment."""
import argparse
import hashlib
import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

CONFIG = "rrf_symbol"
LIMIT = 4
MAX_REPLY = 32_768
ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/corpus/uncertainties.jsonl"


def run_worker(encoder_path):
    from rank_passages import Encoder, MODEL, REVISION, Ranker, chunk_corpus
    from run_inference import read_rows

    artifact = None
    if encoder_path:
        artifact = {}
        for path in sorted(encoder_path.iterdir()):
            if path.is_file() and path.suffix in {".json", ".safetensors", ".bin"}:
                with path.open("rb") as source:
                    artifact[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    encoder = Encoder(encoder_path)
    passages = chunk_corpus(read_rows(CORPUS), "symbol")
    ranker = Ranker(passages, encoder.embed([p["texte"] for p in passages], "passage"))
    fingerprint = {
        "configuration": CONFIG,
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "encoder": MODEL,
        "encoder_revision": REVISION,
        "encoder_artifact": artifact,
        "device": "cpu",
        "limit": LIMIT,
    }
    print(json.dumps(fingerprint), flush=True)
    for line in sys.stdin:
        query = json.loads(line)
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ValueError("Invalid retrieval query")
        embedding = encoder.embed([query], "query")[0]
        ranked = ranker.rank(query, embedding, limit=LIMIT)["rrf"]
        print(json.dumps(ranked, ensure_ascii=False), flush=True)


class RetrievalWorker:
    def __init__(self, interpreter, encoder_path):
        self.command = [str(Path(interpreter).absolute()), "-u", str(Path(__file__).resolve())]
        if encoder_path:
            self.command.extend(["--encoder", str(Path(encoder_path).resolve())])
        self.process = None
        self.fingerprint = None

    def __enter__(self):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.setdefault("OMP_NUM_THREADS", "4")
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.buffer = b""
        try:
            self.fingerprint = self.read_reply(90)
            if self.fingerprint.get("configuration") != CONFIG:
                raise RuntimeError("Unexpected retrieval configuration")
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def read_reply(self, timeout):
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise RuntimeError("Measured retrieval timed out")
                chunk = os.read(self.process.stdout.fileno(), min(4096, MAX_REPLY - len(self.buffer)))
                if not chunk:
                    raise RuntimeError("Measured retrieval closed or exceeded its response limit")
                self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def search(self, subject):
        try:
            self.process.stdin.write(json.dumps(subject).encode() + b"\n")
            self.process.stdin.flush()
            return self.read_reply(15)
        except (OSError, RuntimeError, ValueError):
            if self.process.poll() is None:
                self.process.kill()
            raise RuntimeError("Measured retrieval is unavailable") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path)
    run_worker(parser.parse_args().encoder)
