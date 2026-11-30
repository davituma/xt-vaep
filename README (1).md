# Complexidade Amostral em Modelos de Valoração de Ações no Futebol

Implementação do TCC — Bacharelado em Ciência da Computação, CESUPA, 2026.
Compara a **estabilidade** de Expected Threat (xT) e VAEP sob variação do volume
de partidas de ajuste, com StatsBomb Open Data e bibliotecas de código aberto.

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q                            # 11 testes devem passar
```

Requer Python 3.10–3.12. `numpy<2` é obrigatório (socceraction 1.5.3).

## Comando único

```bash
python run_all.py            # tudo: download → corpus → modelos → curvas → relatórios
python run_all.py --quick    # validação rápida com corpus de teste (~10 min)
python run_all.py --from curves     # retomar de uma etapa
python run_all.py --only compare    # rodar só uma etapa
python run_all.py --list            # ver as etapas
```

Funciona em Windows (PowerShell), macOS e Linux. Ajusta `sample_sizes`
automaticamente ao tamanho do pool de ajuste antes das curvas. Se uma
etapa falhar, para e mostra onde; corrija e retome com `--from`.

## Pipeline (etapa a etapa)

| # | Script | Seção do TC | Produz (numeração do TC) |
|---|---|---|---|
| 00 | `00_discover.py` | 2.2.2 | `coverage_report.csv`: partidas por competição no acervo |
| 01 | `01_download.py` | 2.2.2 e 2.2.3 | `data/raw/<game>.parquet` (SPADL por partida, com retomada) |
| 02 | `02_build_corpus.py` | 2.2.2 e 2.2.4 | corpus validado, partição, Tabela 2 |
| 03 | `03_fit_xt.py` | 2.2.5 | mapa de valores, diagnósticos de N(z), Figuras 8 e 9 |
| 04 | `04_fit_vaep.py` | 2.2.6 | atributos (cache), classificadores, Tabela 3, Figura 10 |
| 05 | `05_compare.py` | 2.2.12 | rankings, concordância, linhas de base, Tabelas 4 a 6, Figura 11 |
| 06 | `06_stability_curves.py` | 2.2.9 | curvas de estabilidade, Tabela 7, Figuras 12 a 16 |
| 07 | `07_generalization.py` | 2.2.11 | Tabela 8 |
| 08 | `08_case_studies.py` | 2.3.8 | Tabela 9, Figura 17 |
| 09 | `09_cost_report.py` | 2.3.9 | Tabela 11 e `environment.csv` |
| 10 | `10_lookup_players.py` | 2.2.12 | postos de jogadores de referência (10, 11 e 14 juntos: Tabela 10, Figuras 18 e 19) |
| 11 | `11_player_figures.py` | 2.2.12 | figuras de jogadores de referência |
| 12 | `12_stability_variants.py` | 2.2.10 | variantes do VAEP, Tabela 12 |
| 13 | `13_concordance_full.py` | 2.3.4 | concordância no conjunto completo |
| 14 | `14_player_compare.py` | 2.2.12 | comparação de jogadores no campo |
| 15 | `15_check_orientation.py` | 2.2.6 | conferência da orientação das ações |
| 16 | `16_more_repetitions.py` | 2.2.9 | completa as curvas até 20 sorteios por tamanho |
| 17 | `17_more_variants.py` | 2.2.10 | completa as variantes do VAEP até 20 sorteios |

Os nomes dos arquivos gerados (`tab05_stability.csv`, `fig06_stability_spearman.png` etc.)
seguem a numeração antiga do projeto; a coluna acima dá a numeração do TC.

```bash
make discover          # 1. veja o relatório, ajuste configs/data.yaml
make download corpus   # 2. baixa (~1,2 s/partida) e monta o corpus
make xt vaep compare   # 3. modelos e comparação
make quick             # 4. estima o tempo das curvas
make curves gen cases cost   # 5. experimentos e relatórios
```

Ou `make all` depois de ajustar as configs. Todos os scripts retomam de onde
pararam; `06` grava linha a linha em `outputs/curves/stability.jsonl`.

## Resultados do TC (vinte sorteios)

Os números do TC usam vinte sorteios por tamanho nas curvas (8 a 512 partidas) e
nas variantes do VAEP (8 a 256 partidas); `run_all.py` roda cinco. Depois do
comando único, rode:

```bash
python scripts/16_more_repetitions.py --sizes 8 16 32 64 128 256 512
python scripts/17_more_variants.py
```

Os dois usam as mesmas sementes do experimento principal, não refazem sorteios já
gravados e podem ser interrompidos e retomados. O 16 confere a reprodutibilidade
antes de começar e gera `tab05_stability.csv`, `tab05b_stability_reps.csv`,
`tab05c_paired_tests.csv` e `tab05d_equivalence.csv`; o 17 gera
`tab09_variants_schedule.csv` e `tab12_sintese_variantes.csv`. Os arquivos
`outputs/curves/stability.jsonl` e `outputs/curves/stability_variants_schedule.jsonl`
da execução reportada no TC estão versionados no repositório.

## Configuração

Tudo que é decisão metodológica está em `configs/`, nunca no código:

- `data.yaml` — competições, filtros, limiar de minutos, split. **Marcado `[AJUSTAR]`.**
- `xt.yaml` — grade, solver, tratamento de células esparsas (suavização aditiva).
- `vaep.yaml` — horizonte, hiperparâmetros do XGBoost.
- `stability.yaml` — tamanhos de amostra e repetições. **Ajuste após `02`.**
- `generalization.yaml` — partições fit/eval.
- `data.test.yaml` — corpus reduzido (3 torneios, 114 partidas) usado para
  validar o pipeline. Copie sobre `data.yaml` para um teste rápido.

## Teste de referência (corpus reduzido)

Com `data.test.yaml` (114 partidas), o pipeline completo roda em **~8 min** e
**<1 GB RAM** em CPU. Números abaixo são só de validação do pipeline, não
resultados do TCC:

| Etapa | Tempo |
|---|---|
| download (114 jogos) | 142 s |
| features VAEP (229k ações) | 14 s |
| ajuste xT | 0,3 s |
| ajuste VAEP | 21 s |
| ponto da curva (xT+VAEP) | ~8 s |

## Estrutura

```
src/
  data/       loader (StatsBomb→SPADL), corpus, splits
  models/     xt.py (implementação própria + diagnósticos N(z)), vaep.py (socceraction+XGBoost)
  evaluation/ rankings, stability (3 métricas + bootstrap), plots
  experiments/ stability_curves, generalization
scripts/      00–17, na ordem
tests/        xT (convergência, monotonicidade, equivalência com referência), métricas
outputs/      figures/ tables/ curves/ logs/cost.csv
```

## Decisões de implementação que importam para o texto

- **Matriz de transição do xT** normalizada pelo total de movimentos *tentados*
  (sucessos + falhas), como em Singh (2019) e na referência. Linhas somam <1;
  o valor "perdido" em passes interceptados é modelado implicitamente.
- **Split por partida, estratificado por competição.** Nunca por evento.
- **Disputa de pênaltis (period 5) excluída**; prorrogação mantida.
- **Estabilidade ≠ acurácia.** O ranking de referência é uma estimativa. O
  código e as figuras usam "estabilidade" e "vs. referência", nunca "acurácia".
- **Assistência** é aproximada como passe/cruzamento bem-sucedido imediatamente
  anterior a um gol da mesma equipe (SPADL não tem o rótulo nativo).
- **xG** do StatsBomb não é carregado no SPADL; a linha de base de finalização
  usa contagem de chutes. Se quiser xG real, é preciso extrair do JSON bruto
  (`shot.statsbomb_xg`) — pendência opcional.

## Licença

MIT. Dados: StatsBomb Open Data (github.com/statsbomb/open-data), uso
não comercial.
