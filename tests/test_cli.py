from typer.testing import CliRunner

from lf.cli import app


def test_cli_mostra_ajuda() -> None:
    resultado = CliRunner().invoke(app, ["--help"])
    assert resultado.exit_code == 0
    assert "Lotofácil" in resultado.output
