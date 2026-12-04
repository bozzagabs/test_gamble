import asyncio
import json
from datetime import date

import httpx
import pytest

from lf.ingest.update import fetch_new, write_new

FAST = {"pause": (0.0, 0.0), "tries": 3}


def payload(n):
    return {
        "concurso": n,
        "data": "01/01/2020",
        "dezenas": [f"{i:02d}" for i in range(1, 16)],
        "dezenasOrdemSorteio": [f"{i:02d}" for i in range(1, 16)],
        "concursoEspecial": False,
        "premiacoes": [{"faixa": f, "ganhadores": 1, "valorPremio": 1.0} for f in range(1, 6)],
        "valorArrecadado": 100.0,
    }


def client(existing, flaky=False):
    calls = {"n": 0}

    def handler(req):
        n = int(req.url.path.rsplit("/", 1)[1])
        calls["n"] += 1
        if flaky and calls["n"] == 1:
            return httpx.Response(503)
        if n in existing:
            return httpx.Response(200, json=payload(n))
        return httpx.Response(404, json={"status": 404})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def run(c, last):
    async def go():
        async with c:
            return await fetch_new(last, c, batch=4, **FAST)

    return asyncio.run(go())


def test_fetches_contiguous_and_stops_at_missing():
    got = run(client({11, 12, 13, 15}), 10)  # 14 missing -> 15 must not be taken
    assert [g["concurso"] for g in got] == [11, 12, 13]


def test_nothing_new():
    assert run(client(set()), 10) == []


def test_retries_5xx():
    assert [g["concurso"] for g in run(client({11}, flaky=True), 10)] == [11]


def test_write_new_validates_and_is_immutable(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    bad = payload(12)
    bad["dezenas"] = ["01"] * 15
    res = write_new([payload(11), bad, payload(13)], raw, tmp_path / "q", date(2026, 1, 1))
    assert res["written"] == [11] and res["quarantined"][0][0] == 12
    assert not (raw / "00013.json").exists()  # stops at the first invalid one
    assert json.loads((raw / "00011.json").read_text())["concurso"] == 11
    with pytest.raises(RuntimeError):
        write_new([payload(11)], raw, tmp_path / "q", date(2026, 1, 1))
