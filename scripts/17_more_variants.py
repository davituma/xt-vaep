"""
Mais repetições na análise de sensibilidade do VAEP (Tabela 12 do TC).

Completa outputs/curves/stability_variants_schedule.jsonl até --reps sorteios
nos tamanhos pedidos, com as MESMAS sementes do experimento principal
(seed*1000 + n*10 + rep), de modo que a comparação entre xT, VAEP e as
variantes continue pareada com o script 16. Os sorteios já gravados não são
refeitos; se interromper, basta rodar de novo.

Uso (na raiz do repositório, com o .venv ativo)
  python scripts/17_more_variants.py --dry-run
  python scripts/17_more_variants.py                      # 20 sorteios em 8 a 256
  python scripts/17_more_variants.py --summary-only       # só refaz o resumo

Saídas
  outputs/curves/stability_variants_schedule.jsonl   (acrescido; backup ao lado)
  outputs/tables/tab09_variants_schedule.csv          (resumo por modelo e tamanho)
  outputs/tables/tab12_sintese_variantes.csv          (linhas da Tabela 12)
  outputs/figures/fig13_variants_spearman_schedule.png e fig14_variants_topk_schedule.png
"""
import argparse
import json
import shutil
import sys
from datetime import datetime

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.config import load, path
from src.experiments import stability_variants as sv

MODELS = ["xt", "vaep", "vaep_reg", "vaep_shrink", "vaep_reg_shrink"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--reps", type=int, default=20, help="total de sorteios por tamanho (padrão 20)")
ap.add_argument("--sizes", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--summary-only", action="store_true")
args = ap.parse_args()

OUT = path("outputs", "curves", "stability_variants_schedule.jsonl")
scfg = load("stability")
sizes = sorted(set(args.sizes))
if args.reps > 80:
    sys.exit("--reps acima de 80 repetiria sementes entre tamanhos.")


def rows():
    if not OUT.exists():
        return []
    return [json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip()]


def first_reaching(g, thr=0.90):
    hit = g[g >= thr]
    return int(hit.index.min()) if len(hit) else None


def summarize(df):
    df = df.drop_duplicates(subset=["model", "n_games", "rep"], keep="last")
    tdir = path("outputs", "tables", "_").parent
    sv.summarize(df).to_csv(tdir / "tab09_variants_schedule.csv")

    m = df.groupby(["model", "n_games"]).agg(
        n_reps=("spearman", "size"), sp=("spearman", "mean"), sd=("spearman", "std"),
        top=("top_k_overlap", "mean"), shift=("median_rank_shift", "mean"))
    out = []
    for mo in MODELS:
        if mo not in m.index.get_level_values(0):
            continue
        g = m.loc[mo]
        row = {"modelo": mo}
        for n in (8, 32, 64, 128, 2048):
            if n in g.index:
                row[f"spearman_{n}"] = round(g.loc[n, "sp"], 3)
                row[f"reps_{n}"] = int(g.loc[n, "n_reps"])
        if 8 in g.index:
            row["desvio_8"] = round(g.loc[8, "sd"], 3)
            row["top20_8"] = round(g.loc[8, "top"], 3)
            row["deslocamento_8"] = round(g.loc[8, "shift"], 1)
        for n in (64, 128):
            if n in g.index:
                row[f"top20_{n}"] = round(g.loc[n, "top"], 3)
        row["partidas_para_0_90"] = first_reaching(g["sp"])
        out.append(row)
    tab = pd.DataFrame(out)
    tab.to_csv(tdir / "tab12_sintese_variantes.csv", index=False)

    # fração da diferença xT menos VAEP fechada pela regularização, com 8 partidas, por sorteio
    w = df[df.n_games == 8].pivot_table(index="rep", columns="model", values="spearman")
    gap = ""
    if {"xt", "vaep", "vaep_reg"} <= set(w.columns):
        frac = (w.vaep_reg - w.vaep) / (w.xt - w.vaep)
        gap = (f"\nregularização com 8 partidas ({len(w)} sorteios): média da média fecha "
               f"{(w.vaep_reg.mean() - w.vaep.mean()) / (w.xt.mean() - w.vaep.mean()):.1%} da diferença; "
               f"por sorteio, mediana {frac.median():.1%} (de {frac.min():.1%} a {frac.max():.1%}); "
               f"regularizado acima do original em {(w.vaep_reg > w.vaep).sum()} de {len(w)} sorteios")
    pd.set_option("display.width", 220)
    print("\n== Síntese das variantes (base da Tabela 12) ==")
    print(tab.to_string(index=False))
    print(gap)

    from src.evaluation import plots
    plots.stability_curves(df[df.model.isin(MODELS)], "spearman",
                           "fig13_variants_spearman_schedule.png", "Spearman vs. referência")
    plots.stability_curves(df[df.model.isin(MODELS)], "top_k_overlap",
                           "fig14_variants_topk_schedule.png", "sobreposição top-20")
    print("\ntabelas: outputs/tables/tab09_variants_schedule.csv e tab12_sintese_variantes.csv")


r = rows()
if args.summary_only:
    if not r:
        sys.exit(f"{OUT} vazio ou inexistente.")
    summarize(pd.DataFrame(r))
    sys.exit(0)

seen = {}
for x in r:
    seen.setdefault((x["n_games"], x["rep"]), set()).add(x["model"])
done = {k for k, v in seen.items() if set(MODELS) <= v}
todo = [(n, k) for n in sizes for k in range(args.reps) if (n, k) not in done]
print(f"arquivo: {OUT}\ntamanhos: {sizes} | sorteios alvo: {args.reps}")
for n in sizes:
    have = sum(1 for k in range(args.reps) if (n, k) in done)
    print(f"  n={n:5d}: {have:2d} feitos, {args.reps - have:2d} a rodar")
cost = path("outputs", "logs", "cost.csv")
per_n, ref = {}, 360.0
if cost.exists():
    c = pd.read_csv(cost)
    p = c[c.stage == "variants_point"].copy()
    if len(p):
        p["n"] = p.meta.str.extract(r"n_games=(\d+)", expand=False).astype(float)
        per_n = p.groupby("n").wall_seconds.mean().to_dict()
    rr = c[c.stage == "variants_reference"]
    if len(rr):
        ref = float(rr.wall_seconds.iloc[-1])
fb = np.mean(list(per_n.values())) if per_n else 100.0
est = ref + sum(per_n.get(float(n), fb) for n, _ in todo)
print(f"total a rodar: {len(todo)} pontos | estimativa: {est / 60:.0f} min")
if args.dry_run:
    sys.exit(0)
if not todo:
    summarize(pd.DataFrame(r))
    sys.exit(0)

if OUT.exists():
    bak = OUT.with_name(f"{OUT.stem}_backup_{datetime.now():%Y%m%d_%H%M%S}.jsonl")
    shutil.copy2(OUT, bak)
    print(f"backup: {bak.name}")

# o sv.run lê tamanhos e repetições do stability.yaml; aqui eles vêm dos argumentos
_orig_load = sv.load


def _load(name):
    cfg = _orig_load(name)
    if name == "stability":
        cfg = {**cfg, "sample_sizes": sizes, "n_repetitions": args.reps}
    return cfg


sv.load = _load

from src.data.corpus import load_corpus
from src.models.vaep import require_fresh_features

actions, players, meta = load_corpus()
X, Y = require_fresh_features(actions)
fit_ids = pd.read_parquet(path("data", "processed", "split_fit.parquet")).game_id.to_numpy()
ev_ids = pd.read_parquet(path("data", "processed", "split_eval.parquet")).game_id.to_numpy()
df = sv.run(actions, X, Y, players, fit_ids, ev_ids, mode="schedule", out=OUT)
summarize(df)
