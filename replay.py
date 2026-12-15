"""Reproduce the four serial requests. Run separately for each checkout."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

params = json.loads(Path("request.json").read_text(encoding="utf-8"))
port = int(os.getenv("PORT", "8098"))
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
with requests.Session() as session:
    session.trust_env = False
    url = f"http://127.0.0.1:{port}"
    session.get(url + "/health", timeout=10).raise_for_status()
    for tag in ["warm", "1", "2", "3"]:
        path = out / f"{tag}.mp4"
        start = time.perf_counter()
        with session.post(
            url + "/v1/videos/sync", data=params, stream=True, timeout=(30, 2400)
        ) as response:
            response.raise_for_status()
            if "json" in response.headers.get("content-type", ""):
                raise RuntimeError("Expected video output")
            headers = time.perf_counter()
            with path.open("xb") as stream:
                for part in response.iter_content(1024 * 1024):
                    stream.write(part)
        total = time.perf_counter() - start
        print(
            json.dumps(
                dict(
                    run=tag,
                    seconds=total,
                    to_headers=headers - start,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            ),
            flush=True,
        )
