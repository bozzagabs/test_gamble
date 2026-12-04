# Âncoras estruturais — retenção exata e teste empírico

Gerado em 2026-12-04 · histórico até o concurso 3845. A retenção "exata" é a fração das
3.268.760 combinações que passa na âncora; "histórico" é a fração dos concursos reais que passou.

> **EV não muda.** Todas as combinações têm 1 em 3.268.760 de ser sorteadas. Uma âncora só
> decide quais combinações você deixa de jogar. Se o histórico passa na âncora na mesma taxa que a
> retenção exata (q alto), o sorteio **não** favorece essa região além do seu tamanho.

| âncora | o que mede | faixa usada | retenção exata | retenção histórica | p | q (BH) | faixa central 90% |
|---|---|---|---|---|---|---|---|
| soma | soma das dezenas | 170–220  | 84.0% | 84.7% | 0.23 | 0.94 | 165–225 (91%) |
| impares | quantidade de ímpares | 6–9  | 88.9% | 88.7% | 0.59 | 1.00 | 6–10 (96%) |
| primos | quantidade de primos | 4–7  | 91.3% | 91.3% | 1.00 | 1.00 | 3–7 (96%) |
| repeticao | repetidas do concurso anterior | 8–10  | 78.9% | 79.0% | 0.95 | 1.00 | 7–11 (97%) |
| moldura | dezenas na moldura do volante | 7–12  | 99.1% | 99.1% | 0.93 | 1.00 | 8–12 (96%) |
| consecutivos | pares de dezenas consecutivas | 3–14  | 100.0% | 100.0% | 1.00 | 1.00 | 6–10 (95%) |
| mult3 | múltiplos de 3 | 3–6 (opcional) | 91.2% | 90.5% | 0.12 | 0.94 | 3–7 (97%) |
| fibonacci | dezenas de Fibonacci | 2–5 (opcional) | 87.6% | 87.8% | 0.71 | 1.00 | 2–6 (98%) |

Retenção conjunta exata das âncoras padrão: **54.5%** das combinações.

## Leitura
- Histórico ≈ exato em todas: nenhuma âncora é "favorecida" pelos sorteios. Se fosse, o q seria baixo.
- Âncoras quase vazias (retenção ≥ 98%): moldura, consecutivos. Com 15 dezenas em 25 é
  matematicamente impossível ter menos de 4 pares consecutivos, então "mínimo 3" não filtra nada.
  Use a faixa central 90% (`--tight`) se quiser que a âncora realmente restrinja.
- Por que "soma 170–220" parece valer algo: porque essa faixa contém 84% de
  todas as combinações. Há mais combinações lá, não cada uma mais provável.
