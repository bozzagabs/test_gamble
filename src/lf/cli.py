"""CLI do Lotofácil Research Lab. Comandos ainda não implementados."""

import typer

app = typer.Typer(help="Lotofácil Research Lab", no_args_is_help=True)


def _pendente(nome: str) -> None:
    typer.echo(f"'{nome}' ainda não implementado.", err=True)
    raise typer.Exit(code=2)


@app.command()
def ingest(
    inicio: int = typer.Option(1, "--from"),
    fim: str = typer.Option("latest", "--to"),
) -> None:
    """Coleta e normaliza concursos."""
    _pendente("ingest")


@app.command()
def diagnose() -> None:
    """Diagnóstico estatístico com correção BH."""
    _pendente("diagnose")


@app.command()
def report() -> None:
    """Gera relatório em out/."""
    _pendente("report")
