# CLAUDE.md — Lotofácil Research Lab

Laboratório local para analisar a Lotofácil com rigor estatístico, gerar
fechamentos otimizados e fazer backtest honesto de filtros.

## Regras epistemológicas (invioláveis)

1. Sorteios são independentes. Nenhum filtro altera a probabilidade de uma
   combinação específica. Sempre que reportar um filtro, reporte também a
   taxa de retenção e diga explicitamente que o EV não muda.
2. Frequência histórica é descritiva. Nunca escreva "número quente vai sair".
   Escreva "saiu X vezes contra Y esperadas, z = Z".
3. Todo padrão precisa de teste com p-valor e correção para multiplicidade
   (Benjamini-Hochberg). Com 25 dezenas testadas, um z de 2,5 isolado é ruído.
4. Separe sempre as três camadas: (a) cobertura, (b) densidade combinatória,
   (c) anti-rateio. Não misture os efeitos numa conclusão só.
5. Distinga faixa fixa de faixa rateada. Em Lotofácil, 11/12/13 são fixas e
   isentas de IR; 14/15 são rateadas e tributadas em 30%. Popularidade do
   bilhete só importa nas duas últimas.
6. Nunca prometa lucro. Reporte o EV calculado (baseline: R$ 1,49 por bilhete
   de R$ 3,50, ou 42,5%) e compare com o custo real.

## Stack

- Python 3.12, gerenciado por `uv`
- `polars` para transformação, `numpy`/`scipy` para estatística
- `duckdb` sobre parquet para consultas analíticas
- `typer` para CLI, `rich` para saída, `pytest` para testes, `ruff` + `mypy`
- Nunca `pandas`. Nunca `requests` síncrono em loop: use `httpx` com semáforo.

## Layout

```
src/lf/
  ingest/    # coleta e normalização
  stats/     # testes, distribuições, diagnóstico
  filters/   # motor de filtros com retenção medida
  wheels/    # geradores de fechamento (cobertura)
  backtest/  # simulador contra histórico
  report/    # geração de relatórios
data/raw/      # json cru, imutável
data/curated/  # parquet normalizado
out/           # relatórios e jogos gerados
```

## Fonte de dados

Primária: `https://servicebus2.caixa.gov.br/portaldeloterias/api/lotofacil/{concurso}`
e `.../lotofacil` (último). Fallback: `https://loteriascaixa-api.herokuapp.com/api/lotofacil`.
Headers `User-Agent` de navegador, `sleep` de 300–500 ms, backoff exponencial
em 429/5xx, 3 tentativas. Nunca sobrescreva `data/raw`; um arquivo por concurso.

## Schema canônico (parquet)

| campo | tipo | regra |
|---|---|---|
| concurso | u32 | chave, monotônica crescente, sem lacunas |
| data | date | <= hoje |
| dezenas | list[u8] | exatamente 15, únicas, 1..25, ordenadas |
| ganhadores_11..15 | u32 | >= 0 |
| premio_11..15 | f64 | >= 0 |
| arrecadacao | f64 | >= 0 |
| acumulado | bool | — |

Validação obrigatória na ingestão: 15 dezenas, sem duplicata, range 1..25,
`sha256` do payload registrado, e reconciliação de contagem de concursos.
Falha em qualquer regra = quarentena, não descarte silencioso.

## Estatística

Baseline sempre hipergeométrico: P(k acertos) = C(15,k)·C(10,15-k)/C(25,15).
Desvios do baseline são o objeto de estudo, não a exceção a ser ignorada.

Testes obrigatórios no relatório de diagnóstico:
- qui-quadrado de uniformidade por dezena (24 gl), com resíduos padronizados
- KS da soma contra a distribuição exata (obtida por programação dinâmica)
- teste de corridas na paridade por concurso
- autocorrelação de ordem 1..5 na taxa de repetição
- qui-quadrado de aderência da distribuição de repetição ao hipergeométrico

Distribuições exatas são calculadas por DP, nunca aproximadas por normal,
exceto para exibição.

## Filtros

Cada filtro é uma função pura `filtro(dezenas: frozenset, contexto) -> bool`,
registrada num catálogo com metadados: retenção medida no histórico, retenção
teórica, e p-valor se for baseado em padrão empírico.

Filtros estruturais (retenção teórica conhecida, sempre disponíveis):
soma 170–220, ímpares 6–9, primos 4–7, repetição 8–10 do concurso anterior,
moldura 7–12, mínimo 3 pares de consecutivos.

Regra de composição: a retenção conjunta precisa ser medida por amostragem,
nunca multiplicada, porque os filtros são correlacionados.

## Fechamentos

- Cobertura mínima teórica para garantir 11 acertos: 10 bilhetes
  (cada bilhete cobre 346.126 dos 3.268.760 resultados).
- Todo fechamento precisa de verificação exaustiva por amostragem massiva
  (>= 500 mil sorteios sintéticos) reportando piso real, média de acertos e
  distribuição de faixas.
- Estratégias válidas: partição em 5 linhas de 5 com exclusão de 2 por linha
  e rotação (piso provado 9); espelho com 5 dezenas fixas e partição 10/10
  das outras 20.
- Nunca apresente um fechamento como "garantido" sem a verificação acima.

## Backtest

`backtest` roda qualquer conjunto de filtros + gerador contra todo o histórico
e devolve: acertos por faixa, retorno financeiro simulado, ROI, drawdown e
comparação com baseline aleatório de mesmo custo. O baseline aleatório é
obrigatório em todo relatório — sem ele o número não significa nada.

## Saídas

`out/relatorio-{timestamp}.md` com: diagnóstico estatístico, tabela de
retenção, EV decomposto, resultado do backtest contra baseline, e os jogos
gerados em `out/jogos-{timestamp}.csv`.

## Convenções

- Nomes e docstrings em português; código em inglês é aceitável em libs.
- Toda função estatística tem teste com caso conhecido.
- Números sempre com separador de milhar pt-BR e 2 casas em dinheiro.
- Commits em Conventional Commits. Nunca commitar `data/raw`.
- Antes de qualquer conclusão nova, rode `pytest` e `ruff`.

## Comandos

```bash
uv run lf ingest --from 1 --to latest
uv run lf diagnose
uv run lf filters retention --all
uv run lf wheel build --strategy partition5 --tickets 10
uv run lf backtest --strategy partition5 --tickets 10
uv run lf report
```

## Critérios de aceite

- Ingestão completa e reconciliada de todo o histórico disponível
- `diagnose` roda sem erro e produz p-valores com correção BH
- Todo fechamento tem piso verificado por amostragem, não por afirmação
- Relatório final contém o baseline aleatório lado a lado
