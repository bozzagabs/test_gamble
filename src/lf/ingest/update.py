"""Incremental update: fetch contests newer than the last stored one, validate, write raw.

Source: the loteriascaixa-api mirror (CLAUDE.md fallback). The official Caixa endpoint answers
automated clients with a CDN block page and uses a different JSON schema, so it is not used here;
adding it would need a tested schema adapter. Rules kept: browser User-Agent, 300-500 ms sleep,
exponential backoff on 429/5xx (3 tries), bounded concurrency (semaphore), raw files immutable,
validation failure => quarantine (nothing is written to data/raw).
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import date
from pathlib import Path

import httpx

from lf.ingest.normalize import build_curated, sha256_bytes, validate

MIRROR = "https://loteriascaixa-api.herokuapp.com/api/lotofacil"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


async def fetch_one(
    client: httpx.AsyncClient,
    n: int,
    sem: asyncio.Semaphore,
    base: str = MIRROR,
    tries: int = 3,
    pause: tuple[float, float] = (0.3, 0.5),
) -> dict | None:
    """Returns the payload, or None if the contest does not exist (404) or cannot be fetched."""
    async with sem:
        for k in range(tries):
            await asyncio.sleep(random.uniform(*pause))
            try:
                r = await client.get(f"{base}/{n}")
            except httpx.HTTPError:
                r = None
            if r is not None:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        return None  # HTML (CDN block page) instead of JSON
                    return data if isinstance(data, dict) and data.get("concurso") == n else None
                if r.status_code != 429 and r.status_code < 500:
                    return None  # 404 and other definitive answers
            await asyncio.sleep(2**k * (0.01 if pause[1] < 0.01 else 1))
    return None


async def fetch_new(last: int, client: httpx.AsyncClient, batch: int = 40, **kw) -> list[dict]:
    """Contiguous payloads last+1, last+2, ... until the first missing one."""
    sem = asyncio.Semaphore(2)
    out: list[dict] = []
    nxt = last + 1
    while True:
        res = await asyncio.gather(
            *[fetch_one(client, n, sem, **kw) for n in range(nxt, nxt + batch)]
        )
        got = []
        for r in res:
            if r is None:
                break
            got.append(r)
        out += got
        if len(got) < batch:
            return out
        nxt += batch


def write_new(payloads: list[dict], raw_dir: Path, quarantine_dir: Path, today: date) -> dict:
    """Validate and write raw files. Stops at the first invalid payload (keeps contiguity)."""
    written, quarantined = [], []
    for r in payloads:
        path = raw_dir / f"{r['concurso']:05d}.json"
        errs = validate(r, today)
        if errs:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            (quarantine_dir / path.name).write_text(
                json.dumps({"erros": errs, "payload": r}, indent=1)
            )
            quarantined.append((r["concurso"], errs))
            break
        body = json.dumps(r, ensure_ascii=False, sort_keys=True, indent=1).encode()
        if path.exists():
            raise RuntimeError(f"{path} already exists; raw is immutable")
        path.write_bytes(body)
        written.append(r["concurso"])
    return {"written": written, "quarantined": quarantined}


def refresh_manifest(raw_dir: Path, out: Path) -> int:
    m = {p.name: sha256_bytes(p.read_bytes()) for p in sorted(raw_dir.glob("*.json"))}
    out.write_text(json.dumps(m, indent=0))
    return len(m)


def update(
    raw_dir: Path = Path("data/raw"),
    parquet: Path = Path("data/curated/lotofacil.parquet"),
    today: date | None = None,
    client: httpx.AsyncClient | None = None,
    **kw,
) -> dict:
    today = today or date.today()
    last = max(int(p.stem) for p in raw_dir.glob("*.json"))

    async def go() -> list[dict]:
        c = client or httpx.AsyncClient(
            headers={"User-Agent": UA}, timeout=30, follow_redirects=True
        )
        async with c:
            return await fetch_new(last, c, **kw)

    payloads = asyncio.run(go())
    res = write_new(payloads, raw_dir, raw_dir.parent / "quarantine_new", today)
    res["last_before"] = last
    if res["written"]:
        n = refresh_manifest(raw_dir, raw_dir.parent / "raw_manifest.json")
        rep = build_curated(raw_dir, parquet, raw_dir.parent / "quarantine.json", today)
        res["curated"] = rep
        res["n_raw"] = n
    return res
