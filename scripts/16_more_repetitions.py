"""
Mais repetições nas curvas de estabilidade (resposta ao parecer da qualificação).

O que faz
  1. Lê outputs/curves/stability.jsonl (a execução reportada, 5 repetições) e
     calcula o que falta para chegar a --reps repetições nos tamanhos pedidos.
  2. Faz cópia de segurança do jsonl com data e hora.
  3. Reajusta a referência (pool de ajuste inteiro, mesmo conjunto de avaliação).
  4. Verificação de reprodutibilidade: recalcula o ponto (8 partidas, rep 0) e
     compara com o valor gravado. Se não bater, para antes de gravar qualquer
     coisa (as repetições novas não seriam comparáveis às antigas).
  5. Roda só os pares (n, rep) que faltam, com a MESMA regra de semente do
     script 06 (seed*1000 + n*10 + rep). As repetições 0 a 4 não são refeitas.
     Grava linha a linha: se interromper (Ctrl+C), basta rodar de novo.
  6. Resume: média, desvio, IC 95% (t) e quantis 10/90 por (modelo, n);
     teste de Wilcoxon pareado xT contra VAEP por n (mesmas partidas sorteadas);
     tamanho de equivalência por interpolação log2 da curva média, com IC por
     bootstrap pareado das repetições; refaz Tabela 5 e Figuras 6 a 10.

Uso (na raiz do repositório, com o .venv ativo)
  python scripts/16_more_repetitions.py --dry-run          # só mostra o plano e o tempo estimado
  python scripts/16_more_repetitions.py                    # 20 repetições em 8, 16, 32, 64, 128, 256
  python scripts/16_more_repetitions.py --reps 30 --sizes 8 16 32 64
  python scripts/16_more_repetitions.py --sizes all        # todos os tamanhos do stability.yaml
  python scripts/16_more_repetitions.py --summary-only     # só refaz tabelas e figuras

Saídas
  outputs/curves/stability.jsonl                 (acrescido; backup ao lado)
  outputs/tables/tab05_stability.csv             (Tabela 5 recalculada)
  outputs/tables/tab05b_stability_reps.csv       (média, desvio, IC 95%, quantis, n de repetições)
  outputs/tables/tab05c_paired_tests.csv         (Wilcoxon pareado por n)
  outputs/tables/tab05d_equivalence.csv          (tamanho de equivalência e razão, com IC)
  outputs/figures/fig06 ... fig10                (refeitas com todas as repetições)
  outputs/logs/cost.csv                          (etapas reps_reference e reps_point,
                                                  separadas das do script 06)
"""
import argparse
import json
import shutil
import sys
from datetime import datetime

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats

from src.config import load, path
from src.cost import CostTracker
from src.data.splits import subset, sample_games
from src.evaluation.stability import all_metrics
from src.experiments import stability_curves as sc
from src.experiments.common import fit_and_rank, restrict_players

METRICS = ["spearman", "top_k_overlap", "median_rank_shift"]
CHECK_KEY = (8, 0)      # ponto usado na verificação de reprodutibilidade
TOL = 1e-6


# ----------------------------------------------------------------------------
# argumentos
# ----------------------------------------------------------------------------
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--reps", type=int, default=20, help="total de repetições por tamanho (padrão 20)")
ap.add_argument("--sizes", nargs="+", default=["8", "16", "32", "64", "128", "256"],
                help="tamanhos a completar, ou 'all' para os do stability.yaml")
ap.add_argument("--dry-run", action="store_true", help="só mostra o plano e o tempo estimado")
ap.add_argument("--summary-only", action="store_true", help="não ajusta nada; refaz tabelas e figuras")
ap.add_argument("--no-check", action="store_true", help="pula a verificação de reprodutibilidade")
ap.add_argument("--force", action="store_true", help="continua mesmo se a verificação falhar (não recomendado)")
ap.add_argument("--boot", type=int, default=2000, help="reamostragens do bootstrap de equivalência")
ap.add_argument("--out", default=None, help="jsonl alternativo (padrão outputs/curves/stability.jsonl)")
args = ap.parse_args()

OUT = path(args.out) if args.out else sc.OUT
scfg = load("stability")
sizes = sorted(scfg["sample_sizes"] if args.sizes == ["all"] else {int(s) for s in args.sizes})
reps = args.reps

# a regra de semente seed*1000 + n*10 + rep só é injetiva se rep < 10*(menor salto entre tamanhos)
all_sizes = sorted(set(scfg["sample_sizes"]) | set(sizes))
gap = min(np.diff(all_sizes)) if len(all_sizes) > 1 else 10 ** 6
if reps > 10 * gap:
    sys.exit(f"--reps {reps} faria sementes repetidas entre tamanhos (máximo {10 * gap}).")


# ----------------------------------------------------------------------------
# utilidades
# ----------------------------------------------------------------------------
def read_rows(out=OUT) -> list:
    if not out.exists():
        return []
    with open(out, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def done_keys(rows) -> set:
    # um par (n, rep) só conta como feito se as duas linhas (xt e vaep) existem
    seen = {}
    for r in rows:
        seen.setdefault((r["n_games"], r["rep"]), set()).add(r["model"])
    return {k for k, m in seen.items() if {"xt", "vaep"} <= m}


def seed_of(n, r):
    return scfg["seed"] * 1000 + n * 10 + r


def time_estimate(todo) -> str:
    log = path("outputs", "logs", "cost.csv")
    per_n, ref = {}, 190.0           # 190 s: referência na execução reportada (Tabela 7)
    if log.exists():
        c = pd.read_csv(log)
        pts = c[c.stage.isin(["stability_point", "reps_point"])].copy()
        if len(pts):
            pts["n"] = pts.meta.str.extract(r"n_games=(\d+)", expand=False).astype(float)
            per_n = pts.groupby("n").wall_seconds.mean().to_dict()
        r = c[c.stage.isin(["stability_reference", "reps_reference"])]
        if len(r):
            ref = float(r.wall_seconds.iloc[-1])
    fallback = np.mean(list(per_n.values())) if per_n else 60.0
    secs = ref + sum(per_n.get(float(n), fallback) for n, _ in todo)
    if not args.no_check:
        secs += per_n.get(8.0, fallback)
    return f"{secs / 60:.0f} min (referência {ref:.0f} s; média por ponto do cost.csv)"


def ci_t(x, level=0.95):
    x = np.asarray(x, float); k = len(x)
    if k < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.5 + level / 2, k - 1) * x.std(ddof=1) / np.sqrt(k)
    return x.mean() - h, x.mean() + h


def n_star(ns, m, thr):
    """Primeiro tamanho em que a curva média atinge thr, por interpolação em log2(n).
    Devolve (valor, censura): censura '<=' se já atinge no menor n, '>' se não atinge."""
    ns = np.asarray(ns, float); m = np.asarray(m, float)
    hit = np.nonzero(m >= thr)[0]
    if len(hit) == 0:
        return ns[-1], ">"
    i = hit[0]
    if i == 0:
        return ns[0], "<="
    l0, l1 = np.log2(ns[i - 1]), np.log2(ns[i])
    return 2 ** (l0 + (thr - m[i - 1]) / (m[i] - m[i - 1]) * (l1 - l0)), ""


# ----------------------------------------------------------------------------
# resumo: tabelas e figuras
# ----------------------------------------------------------------------------
def summarize_all(df: pd.DataFrame):
    tdir = path("outputs", "tables", "_").parent
    # uma linha por (modelo, n, rep); se um ponto foi regravado, vale a última
    df = df.drop_duplicates(subset=["model", "n_games", "rep"], keep="last")

    # Tabela 5 original (média e desvio + diagnósticos), agora com todas as repetições
    sc.summarize(df).to_csv(tdir / "tab05_stability.csv")

    # 5b: média, desvio, IC 95% t, quantis 10/90 e número de repetições
    out = []
    for (model, n), g in df.groupby(["model", "n_games"]):
        row = {"model": model, "n_games": n, "n_reps": len(g)}
        for m in METRICS:
            lo, hi = ci_t(g[m])
            row.update({f"{m}_mean": g[m].mean(), f"{m}_std": g[m].std(ddof=1),
                        f"{m}_ci95_lo": lo, f"{m}_ci95_hi": hi,
                        f"{m}_q10": g[m].quantile(.1), f"{m}_q90": g[m].quantile(.9)})
        out.append(row)
    tab_b = pd.DataFrame(out).sort_values(["model", "n_games"])
    tab_b.round(4).to_csv(tdir / "tab05b_stability_reps.csv", index=False)

    # 5c: Wilcoxon pareado por n (o mesmo sorteio de partidas alimenta xT e VAEP)
    wide = df.pivot_table(index=["n_games", "rep"], columns="model", values=METRICS)
    tests = []
    for n, g in wide.groupby(level="n_games"):
        for m in ["spearman", "top_k_overlap"]:
            d = (g[(m, "xt")] - g[(m, "vaep")]).dropna()
            try:
                w = stats.wilcoxon(d) if (d != 0).any() else None
                stat, p = (w.statistic, w.pvalue) if w is not None else (np.nan, 1.0)
            except ValueError:
                stat, p = np.nan, np.nan
            tests.append({"n_games": n, "metric": m, "n_pairs": len(d),
                          "mean_diff_xt_minus_vaep": d.mean(), "frac_xt_greater": (d > 0).mean(),
                          "wilcoxon_W": stat, "p_value": p,
                          "min_p_possible": 2 / 2 ** len(d) if len(d) else np.nan})
    tab_c = pd.DataFrame(tests)
    tab_c.to_csv(tdir / "tab05c_paired_tests.csv", index=False)

    # 5d: tamanho de equivalência, com bootstrap pareado das repetições dentro de cada n
    sp = wide["spearman"]
    ns = sorted(sp.index.get_level_values("n_games").unique())
    by_n = {n: sp.xs(n, level="n_games").dropna().to_numpy() for n in ns}   # colunas [vaep, xt]
    cols = list(sp.columns)
    iv, ix = cols.index("vaep"), cols.index("xt")

    def curves(sample):
        return (np.array([sample[n][:, iv].mean() for n in ns]),
                np.array([sample[n][:, ix].mean() for n in ns]))

    def table_for(mv, mx):
        res = {}
        for label, thr in [("xT@8", mx[0]), ("0.90", .90), ("0.95", .95), ("0.98", .98)]:
            nv, cv = n_star(ns, mv, thr)
            nx, cx = (ns[0], "") if label == "xT@8" else n_star(ns, mx, thr)
            res[label] = (thr, nv, cv, nx, cx)
        return res

    mv0, mx0 = curves(by_n)
    point = table_for(mv0, mx0)
    rng = np.random.default_rng(scfg["seed"])
    boot = {k: [] for k in point}
    for _ in range(args.boot):
        s = {n: a[rng.integers(0, len(a), len(a))] for n, a in by_n.items()}
        for k, (thr, nv, cv, nx, cx) in table_for(*curves(s)).items():
            boot[k].append((nv, cv, nx))
    eq = []
    for k, (thr, nv, cv, nx, cx) in point.items():
        b = np.array([(v, x) for v, c, x in boot[k] if c == ""], float)
        cens = 1 - len(b) / args.boot
        lo, hi = (np.percentile(b[:, 0], [2.5, 97.5]) if len(b) else (np.nan, np.nan))
        rlo, rhi = (np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]) if len(b) else (np.nan, np.nan))
        # censura: '>' = VAEP não atinge o limiar no maior n; '<=' = xT já atinge no menor n
        pre = ">" if cv == ">" else (">=" if cx == "<=" else "")
        ok_ci = cens <= 0.5           # IC só quando a maioria das reamostragens atinge o limiar
        eq.append({"threshold": k, "spearman_thr": round(thr, 4),
                   "n_vaep": f"{cv}{nv:.0f}",
                   "n_vaep_ci95": f"{lo:.0f} a {hi:.0f}" if ok_ci else "n/d",
                   "n_xt": f"{cx}{nx:.1f}",
                   "ratio": f"{pre}{nv / nx:.0f}x",
                   "ratio_ci95": f"{pre}{rlo:.0f}x a {rhi:.0f}x" if ok_ci else "n/d",
                   "boot_censored_frac": round(cens, 3)})
    tab_d = pd.DataFrame(eq)
    tab_d.to_csv(tdir / "tab05d_equivalence.csv", index=False)

    # figuras 6 a 10, mesmas funções e nomes do script 06
    from src.evaluation import plots
    plots.stability_curves(df, "spearman", "fig06_stability_spearman.png", "Spearman vs. referência")
    plots.stability_curves(df, "top_k_overlap", "fig07_stability_topk.png", "sobreposição top-20")
    plots.stability_curves(df, "median_rank_shift", "fig08_stability_rankshift.png", "deslocamento mediano de posto")
    plots.diagnostic_curve(df, "vaep_scores_auc", "fig09a_vaep_auc.png", "AUC-ROC (P_scores)", model="vaep")
    plots.diagnostic_curve(df, "vaep_scores_brier", "fig09b_vaep_brier.png", "Brier (P_scores)", model="vaep")
    plots.diagnostic_curve(df, "nz_frac_sparse", "fig10_xt_sparse_cells.png", "fração de células esparsas", model="xt")

    # relatório curto no terminal (os números que o TC cita)
    pd.set_option("display.width", 200)
    show = tab_b[["model", "n_games", "n_reps", "spearman_mean", "spearman_std",
                  "spearman_ci95_lo", "spearman_ci95_hi", "top_k_overlap_mean", "top_k_overlap_std"]]
    print("\n== Spearman e top 20 por tamanho (todas as repetições) ==")
    print(show.round(3).to_string(index=False))
    print("\n== Wilcoxon pareado, Spearman xT contra VAEP ==")
    print(tab_c[tab_c.metric == "spearman"][["n_games", "n_pairs", "mean_diff_xt_minus_vaep",
                                              "frac_xt_greater", "p_value", "min_p_possible"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("\n== Tamanho de equivalência (curva média, interpolação log2; IC por bootstrap) ==")
    print(tab_d.to_string(index=False))
    print("\ntabelas: outputs/tables/tab05*.csv | figuras 6 a 10: outputs/figures/")


# ----------------------------------------------------------------------------
# principal
# ----------------------------------------------------------------------------
rows = read_rows()
if args.summary_only:
    if not rows:
        sys.exit(f"{OUT} vazio ou inexistente.")
    summarize_all(pd.DataFrame(rows))
    sys.exit(0)

done = done_keys(rows)
todo = [(n, r) for n in sizes for r in range(reps) if (n, r) not in done]
print(f"arquivo: {OUT}")
print(f"tamanhos: {sizes} | repetições alvo: {reps}")
for n in sizes:
    have = sum(1 for r in range(reps) if (n, r) in done)
    print(f"  n={n:5d}: {have:2d} feitas, {reps - have:2d} a rodar "
          f"(sementes {seed_of(n, 0)} a {seed_of(n, reps - 1)})")
print(f"total a rodar: {len(todo)} pontos | estimativa: {time_estimate(todo)}")
if args.dry_run:
    sys.exit(0)
if not todo:
    print("nada a rodar; refazendo o resumo.")
    summarize_all(pd.DataFrame(rows))
    sys.exit(0)

# dados (mesma carga do script 06)
from src.data.corpus import load_corpus
from src.models.vaep import require_fresh_features

actions, players, meta = load_corpus()
X, Y = require_fresh_features(actions)
fit_ids = pd.read_parquet(path("data", "processed", "split_fit.parquet")).game_id.to_numpy()
eval_ids = pd.read_parquet(path("data", "processed", "split_eval.parquet")).game_id.to_numpy()
too_big = [n for n in sizes if n > len(fit_ids)]
if too_big:
    sys.exit(f"tamanhos {too_big} maiores que o pool de ajuste ({len(fit_ids)} partidas).")

dcfg, xt_cfg, v_cfg = load("data"), load("xt"), load("vaep")
min_min = dcfg["preprocessing"]["min_minutes"]
k = scfg["metrics"]["top_k"]

a_eval = subset(actions, eval_ids); pl_eval = restrict_players(players, eval_ids)
X_eval, Y_eval = X.loc[a_eval.index], Y.loc[a_eval.index]


def run_point(n, r):
    seed = seed_of(n, r)
    ids = sample_games(fit_ids, n, seed)
    a_fit = subset(actions, ids)
    rk_xt, rk_v, diag, _, _ = fit_and_rank(
        a_fit, a_eval, X.loc[a_fit.index], Y.loc[a_fit.index],
        X_eval, Y_eval, pl_eval, min_min, xt_cfg, v_cfg)
    base = {"n_games": n, "rep": r, "seed": int(seed), **diag}
    return [{**base, "model": m, **all_metrics(rk, ref, k)}
            for m, rk, ref in (("xt", rk_xt, ref_xt), ("vaep", rk_v, ref_v))]


# backup antes de qualquer escrita
if OUT.exists():
    bak = OUT.with_name(f"{OUT.stem}_backup_{datetime.now():%Y%m%d_%H%M%S}.jsonl")
    shutil.copy2(OUT, bak)
    print(f"backup: {bak.name}")

# referência (não sobrescreve reference_diag.json da execução reportada)
with CostTracker("reps_reference", n_games=len(fit_ids)):
    a_ref = subset(actions, fit_ids)
    ref_xt, ref_v, ref_diag, _, _ = fit_and_rank(
        a_ref, a_eval, X.loc[a_ref.index], Y.loc[a_ref.index], X_eval, Y_eval,
        pl_eval, min_min, xt_cfg, v_cfg)
old_ref = path("outputs", "curves", "reference_diag.json")
if old_ref.exists():
    od = json.loads(old_ref.read_text(encoding="utf-8"))
    for key in ["vaep_scores_auc", "vaep_concedes_auc", "xt_iterations"]:
        if key in od and key in ref_diag and abs(float(od[key]) - float(ref_diag[key])) > TOL:
            print(f"AVISO: referência difere da gravada em {key}: {od[key]} contra {ref_diag[key]}")

# verificação de reprodutibilidade no ponto (8, 0)
if not args.no_check and CHECK_KEY in done:
    stored = {r["model"]: r for r in rows if (r["n_games"], r["rep"]) == CHECK_KEY}
    with CostTracker("reps_point", n_games=CHECK_KEY[0], rep=CHECK_KEY[1], check=True):
        again = {r["model"]: r for r in run_point(*CHECK_KEY)}
    diffs = {f"{m}.{met}": abs(stored[m][met] - again[m][met])
             for m in ("xt", "vaep") for met in ("spearman", "top_k_overlap")}
    worst = max(diffs.values())
    print("verificação (8 partidas, rep 0): " +
          ", ".join(f"{k}={stored[k.split('.')[0]][k.split('.')[1]]:.4f}->"
                    f"{again[k.split('.')[0]][k.split('.')[1]]:.4f}" for k in diffs))
    if worst > TOL:
        msg = ("a execução atual NÃO reproduz o ponto gravado (diferença máxima "
               f"{worst:.2e}). Ambiente, dados ou config mudaram desde a execução reportada; "
               "as repetições novas não seriam comparáveis às antigas.\n"
               "Opções: (a) restaurar o ambiente da execução reportada; "
               "(b) rodar tudo de novo com --out outputs/curves/stability_v2.jsonl "
               "(nenhuma repetição antiga é reaproveitada); (c) --force (não recomendado).")
        if not args.force:
            sys.exit("PARADO: " + msg)
        print("AVISO --force: " + msg)
    else:
        print("ok: reproduz o ponto gravado.")
elif not args.no_check:
    print(f"verificação pulada: {CHECK_KEY} não está no arquivo (execução nova).")

# pontos que faltam
try:
    from tqdm import tqdm
    it = tqdm(todo, desc="repetições")
except ImportError:
    it = todo
with open(OUT, "a", encoding="utf-8") as f:
    for n, r in it:
        with CostTracker("reps_point", n_games=n, rep=r):
            new = run_point(n, r)
        for row in new:
            f.write(json.dumps(row) + "\n")
        f.flush()

summarize_all(pd.DataFrame(read_rows()))
