from __future__ import annotations

import json
from pathlib import Path

import typer
from rich import print

from lf.ingest.normalize import build_curated, split_bundle

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Lotofácil Research Lab."""


@app.command()
def ingest(bundle: Path = Path("data/source/lotofacil_bundle.json")) -> None:
    """Split bundle -> data/raw/*.json, validate, write data/curated/lotofacil.parquet."""
    manifest = split_bundle(bundle, Path("data/raw"))
    Path("data/raw_manifest.json").write_text(json.dumps(manifest, indent=0))
    report = build_curated(
        Path("data/raw"), Path("data/curated/lotofacil.parquet"), Path("data/quarantine.json")
    )
    print(report)
    if report["gaps"] or report["quarantined"] or not report["dates_monotonic"]:
        raise typer.Exit(1)


@app.command()
def diagnose() -> None:
    """Run the Phase-2 diagnostics and write out/diagnostico.md."""
    import polars as pl

    from lf.report.diagnostico import render
    from lf.stats.diagnostics import run_all

    df = pl.read_parquet("data/curated/lotofacil.parquet")
    res = run_all(df)
    Path("out").mkdir(exist_ok=True)
    md = render(res, int(df["concurso"][0]), int(df["concurso"][-1]))
    Path("out/diagnostico.md").write_text(md)
    print("[green]out/diagnostico.md written[/green]")


@app.command()
def rateio() -> None:
    """Phase 3: popularity/jackpot analysis -> out/rateio.md + out/bilhetes_baixa_popularidade.csv."""
    import polars as pl

    from lf.report.rateio import run

    df = pl.read_parquet("data/curated/lotofacil.parquet")
    Path("out").mkdir(exist_ok=True)
    Path("out/rateio.md").write_text(run(df, Path("out")))
    print("[green]out/rateio.md written[/green]")


if __name__ == "__main__":
    app()
