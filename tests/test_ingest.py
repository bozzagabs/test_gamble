from datetime import date

from lf.ingest.normalize import validate

GOOD = {
    "dezenas": [f"{i:02d}" for i in range(1, 16)],
    "data": "01/01/2020",
    "premiacoes": [{"faixa": f, "ganhadores": 1, "valorPremio": 1.0} for f in range(1, 6)],
    "valorArrecadado": 0,
}


def test_valid():
    assert validate(GOOD, date(2026, 1, 1)) == []


def test_rejects_bad():
    assert validate({**GOOD, "dezenas": ["01"] * 15}, date(2026, 1, 1))
    assert validate(
        {**GOOD, "dezenas": [f"{i:02d}" for i in range(11, 26)] + ["26"]}, date(2026, 1, 1)
    )
    assert validate({**GOOD, "data": "01/01/2099"}, date(2026, 1, 1))
