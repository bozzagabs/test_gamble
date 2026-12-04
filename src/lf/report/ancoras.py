from __future__ import annotations

from datetime import date


def render(rows: list[dict], joint: float, last: int) -> str:
    body = "\n".join(
        f"| {r['name']} | {r['label']} | {r['lo']}–{r['hi']} {'' if r['default'] else '(opcional)'} | "
        f"{r['exact']:.1%} | {r['hist']:.1%} | {r['p']:.2f} | {r['q']:.2f} | "
        f"{r['c90'][0]}–{r['c90'][1]} ({r['c90'][2]:.0%}) |"
        for r in rows
    )
    vac = [r["name"] for r in rows if r["exact"] >= 0.98]
    return f"""# Âncoras estruturais — retenção exata e teste empírico

Gerado em {date.today()} · histórico até o concurso {last}. A retenção "exata" é a fração das
3.268.760 combinações que passa na âncora; "histórico" é a fração dos concursos reais que passou.

> **EV não muda.** Todas as combinações têm 1 em 3.268.760 de ser sorteadas. Uma âncora só
> decide quais combinações você deixa de jogar. Se o histórico passa na âncora na mesma taxa que a
> retenção exata (q alto), o sorteio **não** favorece essa região além do seu tamanho.

| âncora | o que mede | faixa usada | retenção exata | retenção histórica | p | q (BH) | faixa central 90% |
|---|---|---|---|---|---|---|---|
{body}

Retenção conjunta exata das âncoras padrão: **{joint:.1%}** das combinações.

## Leitura
- Histórico ≈ exato em todas: nenhuma âncora é "favorecida" pelos sorteios. Se fosse, o q seria baixo.
- Âncoras quase vazias (retenção ≥ 98%): {", ".join(vac) or "nenhuma"}. Com 15 dezenas em 25 é
  matematicamente impossível ter menos de 4 pares consecutivos, então "mínimo 3" não filtra nada.
  Use a faixa central 90% (`--tight`) se quiser que a âncora realmente restrinja.
- Por que "soma 170–220" parece valer algo: porque essa faixa contém {rows[0]["exact"]:.0%} de
  todas as combinações. Há mais combinações lá, não cada uma mais provável.
"""
