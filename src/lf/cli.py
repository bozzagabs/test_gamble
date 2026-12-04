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


@app.command()
def anchors() -> None:
    """Anchor catalog: exact vs historical retention, p-values, suggested ranges -> out/ancoras.md."""
    import polars as pl

    from lf.filters.catalog import anchor_mask, default_names, empirical_table, universe_values
    from lf.report.ancoras import render

    df = pl.read_parquet("data/curated/lotofacil.parquet").sort("concurso")
    dez = df["dezenas"].to_list()
    prev = frozenset(dez[-1])
    uv = universe_values(prev)
    rows = empirical_table(dez, uv)
    joint = float(anchor_mask(uv, default_names()).mean())
    Path("out").mkdir(exist_ok=True)
    Path("out/ancoras.md").write_text(render(rows, joint, int(df["concurso"][-1])))
    print("[green]out/ancoras.md written[/green]")


@app.command()
def tickets(
    n: int = typer.Option(17, help="bilhetes a gerar"),
    anchors_: str = typer.Option(
        "default", "--anchors", help="default | all | none | lista,separada,por,virgula"
    ),
    tight: bool = typer.Option(False, help="usar faixa central de 90% em vez da faixa do catálogo"),
    seed: int = typer.Option(0, help="0 = semana ISO atual (reprodutível dentro da semana)"),
    dmin: int = typer.Option(4, help="mínimo de dezenas diferentes entre quaisquer 2 bilhetes"),
    prev: str = typer.Option(
        "", help="dezenas do concurso anterior (ex: 1,2,3,...); padrão = último do banco"
    ),
    save: bool = typer.Option(False, help="gravar em data/jogados.csv para não repetir depois"),
) -> None:
    """Weekly ticket generator (anchors + low popularity + diversity)."""
    from datetime import date

    import polars as pl
    from rich.table import Table

    from lf.filters.catalog import CATALOG, default_names
    from lf.tickets.generate import describe, generate, load_played, save_csv

    df = pl.read_parquet("data/curated/lotofacil.parquet").sort("concurso")
    iso = date.today().isocalendar()
    label = f"{iso.year}-W{iso.week:02d}"
    seed = seed or iso.year * 100 + iso.week
    names = (
        default_names()
        if anchors_ == "default"
        else list(CATALOG)
        if anchors_ == "all"
        else ([] if anchors_ == "none" else [a.strip() for a in anchors_.split(",")])
    )
    bad = [a for a in names if a not in CATALOG]
    if bad:
        raise typer.BadParameter(f"âncora desconhecida: {bad}; válidas: {list(CATALOG)}")
    pv = frozenset(int(x) for x in prev.split(",")) if prev else None
    last = int(df["concurso"][-1])
    played = load_played(Path("data/jogados.csv"))
    plan = generate(df, n, names, tight, seed, dmin=dmin, prev=pv, played=played)
    info = describe(plan.tickets, plan.prev)

    show = {
        "soma": "Σ",
        "impares": "ímp",
        "primos": "pri",
        "repeticao": "rep",
        "moldura": "mol",
        "consecutivos": "cons",
    }
    t = Table(title=f"{n} bilhetes · semana {label} · seed {seed}")
    t.add_column("#", justify="right", no_wrap=True)
    t.add_column("dezenas", no_wrap=True)
    t.add_column("pop", justify="right", no_wrap=True)
    for k, head in show.items():
        if k in info[0]:
            t.add_column(head, justify="right", no_wrap=True)
    for i, (tk, sc, inf) in enumerate(zip(plan.tickets, plan.scores, info, strict=True), 1):
        t.add_row(
            str(i),
            " ".join(f"{j + 1:02d}" for j in range(25) if tk[j]),
            f"{sc:.2f}",
            *[str(inf[k]) for k in show if k in inf],
        )
    print(t)
    anc = ", ".join(f"{a} {lo}–{hi}" for a, (lo, hi) in plan.ranges.items()) or "nenhuma"
    print(f"[bold]Âncoras:[/bold] {anc}")
    if plan.prev is not None and pv is None:
        print(
            f"[yellow]'repeticao' usa o concurso {last} do banco como anterior. Se já houve "
            f"sorteio depois, passe --prev com as dezenas dele (a âncora só vale para o concurso "
            f"seguinte ao informado).[/yellow]"
        )
    print(
        f"Combinações: {plan.n_total:,} → pós-âncoras {plan.n_anchor:,} "
        f"({plan.n_anchor / plan.n_total:.1%}) → elegíveis {plan.n_eligible:,} → pool {plan.n_pool:,}"
    )
    print(
        "[bold]Lembrete:[/bold] cada bilhete tem 1 em 3.268.760 de acertar 15, com ou sem âncoras. "
        "Âncoras e baixa popularidade não mudam isso; só descartam combinações e (a segunda) "
        "aumenta o prêmio se você acertar 14/15."
    )
    if save:
        save_csv(Path("data/jogados.csv"), plan, label)
        save_csv(Path(f"out/bilhetes_{label}.csv"), plan, label)
        print(f"[green]gravado em data/jogados.csv e out/bilhetes_{label}.csv[/green]")


if __name__ == "__main__":
    app()
