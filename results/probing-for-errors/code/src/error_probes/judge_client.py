"""HTTP client for the judge server (vLLM, OpenAI-compatible). Standard library only.

The link to the GPU host drops for a few seconds now and then, so a failed request is tried again for
about 47 seconds before the run gives up.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request

WAITS = (1, 2, 4, 8, 16, 16)  # seconds between tries


def call(url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    for wait in (*WAITS, None):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500 or wait is None:
                raise SystemExit(f"{url}: HTTP {e.code}: {e.read()[:300]!r}")
        except (OSError, http.client.HTTPException) as e:  # refused, reset, timed out, cut off in the middle
            if wait is None:
                raise SystemExit(f"{url}: {e!r}")
        time.sleep(wait)
    raise AssertionError("unreachable")


def check_server(base_url: str, cfg: dict) -> dict:
    """The server's entry for cfg["served_name"]; exits if it serves another model."""
    base = base_url.rstrip("/")
    served = {m["id"]: m for m in call(f"{base}/models")["data"]}
    if cfg["served_name"] not in served:
        raise SystemExit(f"{base} serves {sorted(served)}, not {cfg['served_name']}")
    root = served[cfg["served_name"]].get("root")
    if root != cfg["model"]:  # the server does not report the revision; its start command pins it
        raise SystemExit(f"{cfg['served_name']} at {base} is {root}, not {cfg['model']}")
    return served[cfg["served_name"]]


def chat(base_url: str, cfg: dict, content: str, **extra) -> dict:
    """The first choice of the reply to one user message, with the settings of a judge config."""
    r = call(f"{base_url.rstrip('/')}/chat/completions", {
        "model": cfg["served_name"], "messages": [{"role": "user", "content": content}],
        "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
        "chat_template_kwargs": cfg["chat_template_kwargs"], **extra})
    return r["choices"][0]
