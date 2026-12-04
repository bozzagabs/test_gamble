"""Split the raw bundle into one file per contest, validate, and build the curated parquet."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import polars as pl

FIXED_BANDS = {1: 15, 2: 14, 3: 13, 4: 12, 5: 11}  # faixa -> acertos


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def split_bundle(bundle: Path, raw_dir: Path) -> dict[str, str]:
    """Write data/raw/{concurso:05d}.json (never overwrites). Returns {filename: sha256}."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads(bundle.read_bytes())
    manifest: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: r["concurso"]):
        path = raw_dir / f"{r['concurso']:05d}.json"
        payload = json.dumps(r, ensure_ascii=False, sort_keys=True, indent=1).encode()
        if path.exists():
            if sha256_bytes(path.read_bytes()) != sha256_bytes(payload):
                raise RuntimeError(f"{path} exists with different content; raw is immutable")
        else:
            path.write_bytes(payload)
        manifest[path.name] = sha256_bytes(payload)
    return manifest


def validate(r: dict, today: date) -> list[str]:
    errs: list[str] = []
    dz = [int(x) for x in r.get("dezenas", [])]
    if len(dz) != 15:
        errs.append(f"len(dezenas)={len(dz)}")
    if len(set(dz)) != len(dz):
        errs.append("dezenas duplicadas")
    if any(not 1 <= x <= 25 for x in dz):
        errs.append("dezena fora de 1..25")
    if dz != sorted(dz):
        errs.append("dezenas nao ordenadas")
    try:
        if datetime.strptime(r["data"], "%d/%m/%Y").date() > today:
            errs.append("data no futuro")
    except (KeyError, ValueError, TypeError):
        errs.append("data invalida")
    prem = {p["faixa"]: p for p in r.get("premiacoes", [])}
    if set(prem) != set(FIXED_BANDS):
        errs.append("faixas de premiacao incompletas")
    for p in prem.values():
        if p["ganhadores"] < 0 or p["valorPremio"] < 0:
            errs.append("ganhadores/premio negativo")
    if (r.get("valorArrecadado") or 0) < 0:
        errs.append("arrecadacao negativa")
    return errs


def build_curated(raw_dir: Path, out: Path, quarantine: Path, today: date | None = None) -> dict:
    today = today or date.today()
    good: list[dict] = []
    bad: list[dict] = []
    for f in sorted(raw_dir.glob("*.json")):
        r = json.loads(f.read_bytes())
        errs = validate(r, today)
        if errs:
            bad.append({"concurso": r.get("concurso"), "erros": errs, "arquivo": f.name})
            continue
        prem = {p["faixa"]: p for p in r["premiacoes"]}
        row = {
            "concurso": r["concurso"],
            "data": datetime.strptime(r["data"], "%d/%m/%Y").date(),
            "dezenas": sorted(int(x) for x in r["dezenas"]),
            "dezenas_sorteio": [int(x) for x in r["dezenasOrdemSorteio"]],
            "especial": bool(r["concursoEspecial"]),
            "arrecadacao": float(r.get("valorArrecadado") or 0.0),
            "acumulado": bool(r.get("acumulou")),
            "acumulado_proximo": float(r.get("valorAcumuladoProximoConcurso") or 0.0),
            "estimado_proximo": float(r.get("valorEstimadoProximoConcurso") or 0.0),
            "sha256": sha256_bytes(f.read_bytes()),
        }
        for faixa, k in FIXED_BANDS.items():
            row[f"ganhadores_{k}"] = int(prem[faixa]["ganhadores"])
            row[f"premio_{k}"] = float(prem[faixa]["valorPremio"])
        good.append(row)

    df = (
        pl.DataFrame(good)
        .with_columns(
            pl.col("concurso").cast(pl.UInt32),
            pl.col("dezenas").cast(pl.List(pl.UInt8)),
            pl.col("dezenas_sorteio").cast(pl.List(pl.UInt8)),
            *[pl.col(f"ganhadores_{k}").cast(pl.UInt32) for k in range(11, 16)],
        )
        .sort("concurso")
    )

    ids = df["concurso"].to_list()
    gaps = sorted(set(range(ids[0], ids[-1] + 1)) - set(ids))
    sorted_ok = df["data"].is_sorted()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    if bad:
        quarantine.parent.mkdir(parents=True, exist_ok=True)
        quarantine.write_text(json.dumps(bad, indent=1))
    return {
        "n": df.height,
        "first": ids[0],
        "last": ids[-1],
        "gaps": gaps,
        "dates_monotonic": sorted_ok,
        "quarantined": len(bad),
        "zero_arrecadacao": int((df["arrecadacao"] == 0).sum()),
    }
