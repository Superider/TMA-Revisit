"""Run each model sequentially on a temporary authenticated loopback endpoint."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

from measure3 import HERE, TAGS, model


def grade(reply, accepted):
    return reply.strip().casefold().strip(" .!?\n\t") in accepted.split(",")


@contextmanager
def serve(binary, source, device, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRA_", "TMA_", "LLAMA_ARG_"))}
    env.update(CUDA_VISIBLE_DEVICES=str(device), TRA_TIJ="0")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp).resolve()
        shutil.copyfile(source, path / "input.gguf")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        key = secrets.token_hex(24)
        def request(endpoint, body=None):
            req = Request(f"http://127.0.0.1:{port}/{endpoint}",
                          data=json.dumps(body).encode() if body else None,
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urlopen(req, timeout=60) as res:
                return json.load(res)
        args = [binary.resolve(), "--host", "127.0.0.1", "--port", str(port),
                "--api-key", key, "-m", "input.gguf", "--alias", "Granite",
                "-ngl", "99", "-c", "8192", "-np", "1", "-b", "512", "-ub", "512",
                "-fa", "on", "--jinja"]
        with (path / "server.log").open("wb") as log:
            proc = subprocess.Popen(args, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError((path / "server.log").read_text(errors="replace")[-500:].replace(key, "REDACTED"))
                    try:
                        if request("health")["status"] == "ok":
                            break
                    except OSError:
                        time.sleep(.5)
                else:
                    raise RuntimeError("server timeout")

                def chat(messages, length):
                    answer = request("v1/chat/completions", dict(model="Granite", messages=messages,
                                     temperature=0, top_k=1, seed=1, max_tokens=length, cache_prompt=False))
                    return answer["choices"][0]["message"]["content"]
                yield chat
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def run(args):
    folder = args.root / "p3"
    for tag in args.tags:
        output = folder / (tag + ".answers")
        if output.exists():
            raise FileExistsError(output)
        with serve(args.server, model(args.root, args.source, tag), args.device, folder) as chat:
            if args.replay:
                history = json.loads(args.replay.read_text())
                replies = [chat(context, 192) for context in (history, history[-1:])]
                (folder / (tag + ".private.json")).write_text(json.dumps(replies))
            rows = []
            for row in (HERE / "short_answers.txt").read_text().splitlines():
                category, text, accepted = row.split("|")
                prompt = text + " Reply with just the answer, no explanation or units."
                reply = chat([dict(role="user", content=prompt)], 16)
                rows.append(dict(category=category, answer=reply, correct=grade(reply, accepted)))
            output.write_text(json.dumps(rows, indent=2))
            print(tag, sum(x["correct"] for x in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("server", type=Path)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    p.add_argument("--replay", type=Path, help="optional private JSON history ending with a user message")
    run(p.parse_args())
