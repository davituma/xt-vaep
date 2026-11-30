"""
Comparação visual xT x VAEP por jogador: um zagueiro, um meio campista e um atacante.

    python scripts/14_player_compare.py
    python scripts/14_player_compare.py --zagueiro "van Dijk" --meio Modric --atacante Messi
    python scripts/14_player_compare.py --lista DEF        # candidatos por posição (DEF, MID, FWD)
    python scripts/14_player_compare.py --top-n 40 --prefix fig15

Usa os modelos já treinados em outputs/models/ e o conjunto de AVALIAÇÃO, os
mesmos que geram outputs/tables/rankings_full.csv. Roda em cerca de um minuto.

Saídas:
    outputs/figures/<prefix>_painel_acoes.png   3 posições x 2 modelos: ações de maior |valor| no campo
    outputs/figures/<prefix>_painel_zonas.png   3 posições x 2 modelos: valor por zona, por 90 min
    outputs/figures/<prefix>_tipos.png          valor por 90 min por família de ação, xT x VAEP
    outputs/figures/<prefix>_<jogador>.png      figura individual (ações + zonas), boa para slide
    outputs/tables/tab10_player_compare_summary.csv
    outputs/tables/tab10_player_compare_types.csv
"""
import argparse, sys, unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mplsoccer import Pitch
from socceraction.spadl import config as spadlcfg

import _bootstrap  # noqa: F401
from src.config import load, path
from src.data.corpus import load_corpus
from src.data.splits import subset
from src.models import xt as xtmod
from src.models.vaep import VAEP, require_fresh_features

L, W = spadlcfg.field_length, spadlcfg.field_width
FIG = lambda name: path("outputs", "figures", name)  # noqa: E731

# ---- cores: sinal do valor (positivo/negativo) e identidade do modelo usam pares diferentes ----
INK, INK2, MUTED, SURFACE, LINE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#b9b7b0"
POS, NEG, MID = "#2a78d6", "#eb6834", "#f0efec"        # ganho, perda, ponto neutro
C_XT, C_VAEP = "#1baf7a", "#6250d6"
DIVERGING = LinearSegmentedColormap.from_list("perda_ganho", [NEG, MID, POS])

FAMILY = {
    "pass": "Passes", "dribble": "Conduções", "cross": "Cruzamentos", "take_on": "Dribles",
    "throw_in": "Bola parada", "freekick_short": "Bola parada", "freekick_crossed": "Bola parada",
    "corner_crossed": "Bola parada", "corner_short": "Bola parada", "goalkick": "Bola parada",
    "shot": "Finalizações", "shot_freekick": "Finalizações", "shot_penalty": "Finalizações",
    "tackle": "Ações defensivas", "interception": "Ações defensivas", "clearance": "Ações defensivas",
}
ORDER = ["Passes", "Conduções", "Cruzamentos", "Dribles", "Bola parada", "Finalizações",
         "Ações defensivas", "Outras"]
ROLES = [("zagueiro", "Zagueiro", "DEF"), ("meio", "Meio campista", "MID"), ("atacante", "Atacante", "FWD")]


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", str(s))
                   if unicodedata.category(c) != "Mn").lower()


def br(x, nd=2, sign=False):
    """Número no padrão brasileiro (vírgula decimal)."""
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if float(s) == 0:                       # evita "+0,00" e o zero negativo
        s = f"{0:.{nd}f}"
    return s.replace(".", ",").replace("-", "\u2212")   # sinal de menos tipográfico


def load_models():
    grid = path("outputs", "models", "xt_grid.npy")
    ms, mc = path("outputs", "models", "vaep_scores.json"), path("outputs", "models", "vaep_concedes.json")
    faltam = [p.name for p in (grid, ms, mc) if not p.exists()]
    if faltam:
        sys.exit(f"modelos ausentes em outputs/models/: {', '.join(faltam)}\n"
                 "rode antes:  python run_all.py --only xt   e   python run_all.py --only vaep")
    xt = xtmod.from_config(load("xt"))
    xt.xT = np.load(grid)
    v = VAEP(load("vaep")["xgboost"])
    for alvo, arq in (("scores", ms), ("concedes", mc)):
        m = xgb.XGBClassifier(); m.load_model(str(arq)); v.models[alvo] = m
    return xt, v


def load_rankings(players):
    rk = pd.read_csv(path("outputs", "tables", "rankings_full.csv"), index_col=0)
    nick = players.dropna(subset=["nickname"]).groupby("player_id").nickname.first()
    rk["display"] = nick.reindex(rk.index).fillna(rk.player_name)
    rk["_key"] = (rk.player_name + " | " + rk.display).map(strip_accents)
    for m in ("xt", "vaep"):
        rk[f"rank_{m}"] = rk[f"{m}_p90"].rank(ascending=False, method="min").astype(int)
        rk[f"rank_{m}_pos"] = rk.groupby("pos_group")[f"{m}_p90"].rank(ascending=False, method="min").astype(int)
    rk["n_pos"] = rk.groupby("pos_group").player_name.transform("size")
    return rk


def pick(rk, termo, grupo):
    m = rk[rk._key.str.contains(strip_accents(termo), regex=False)]
    if m.empty:
        # corpus reduzido (run_all.py --quick) pode não ter o jogador pedido: usa o de mais minutos
        m = rk[rk.pos_group == grupo]
        if m.empty:
            sys.exit(f"nenhum jogador do grupo {grupo} no conjunto de avaliação.")
        m = m.sort_values("minutes", ascending=False).head(1)
        print(f"  aviso: nenhum jogador com '{termo}' no conjunto de avaliação; usando {m.display.iloc[0]} "
              f"(mais minutos em {grupo}). Candidatos: python scripts/14_player_compare.py --lista {grupo}")
    m = m.sort_values("minutes", ascending=False)
    if len(m) > 1:
        print(f"  '{termo}' casa com {len(m)} jogadores ({', '.join(m.display.head(4))}); usando {m.display.iloc[0]}.")
    r = m.iloc[0]
    if r.pos_group != grupo:
        print(f"  aviso: {r.display} está classificado como {r.pos_group} ({r.position}), não {grupo}.")
    return r


def list_candidates(rk, grupo, n=40):
    c = rk[rk.pos_group == grupo].sort_values("minutes", ascending=False).head(n)
    print(f"{grupo}: {len(c)} jogadores com mais minutos no conjunto de avaliação "
          f"(postos entre os {len(rk)} jogadores ranqueados)")
    print(c[["display", "position", "minutes", "rank_xt", "rank_vaep"]].to_string(index=False))


def value_all(a_ev, X, xt, v):
    """Valora todo o conjunto de avaliação (o VAEP precisa da partida inteira) e devolve por ação."""
    vals = v.rate(a_ev, X.loc[a_ev.index])
    d = a_ev[["game_id", "player_id", "type_name", "result_name", "start_x", "start_y", "end_x", "end_y"]].copy()
    d["xt"] = xt.rate(a_ev)
    d["vaep"], d["vaep_of"], d["vaep_def"] = vals.vaep_value, vals.offensive_value, vals.defensive_value
    d["familia"] = d.type_name.map(FAMILY).fillna("Outras")
    return d


# ---------------------------------------------------------------------------
# desenho
# ---------------------------------------------------------------------------
def new_pitch():
    return Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, pitch_color=SURFACE,
                 line_color=LINE, linewidth=1, line_zorder=2)


def draw_actions(pitch, ax, d, col, top_n):
    """As top_n ações de maior |valor| do jogador segundo o modelo `col`."""
    d = d.dropna(subset=[col])
    d = d.reindex(d[col].abs().nlargest(top_n).index)
    if d.empty:
        return
    vmax = float(d[col].abs().max()) or 1.0
    rel = (d[col].abs() / vmax).to_numpy()
    dist = np.hypot(d.end_x - d.start_x, d.end_y - d.start_y).to_numpy()
    kind = np.where(d.familia.eq("Finalizações"), "shot",
                    np.where(d.familia.eq("Ações defensivas"), "def",
                             np.where(dist < 1.5, "point", "move")))
    for positive, color in ((True, POS), (False, NEG)):
        sel = (d[col].to_numpy() >= 0) == positive
        rgb = matplotlib.colors.to_rgb(color)
        mv = sel & (kind == "move")
        if mv.any():
            rgba = [(*rgb, .45 + .55 * r) for r in rel[mv]]
            pitch.arrows(d.start_x[mv], d.start_y[mv], d.end_x[mv], d.end_y[mv], ax=ax, color=rgba,
                         width=1.6, headwidth=4.5, headlength=4.5, zorder=3)
        sh = sel & (kind == "shot")
        if sh.any():
            pitch.lines(d.start_x[sh], d.start_y[sh], d.end_x[sh], d.end_y[sh], ax=ax, color=color,
                        lw=.9, alpha=.55, linestyle=(0, (3, 2)), zorder=3)
        for k, marker, base in (("shot", "*", 110), ("def", "s", 34), ("point", "o", 30)):
            mk = sel & (kind == k)
            if mk.any():
                pitch.scatter(d.start_x[mk], d.start_y[mk], ax=ax, marker=marker, s=base + 2.2 * base * rel[mk],
                              color=color, edgecolors=SURFACE, linewidths=.9, alpha=.95, zorder=4)


def zone_values(pitch, d, col, minutes, bins):
    """Valor somado por zona de origem da ação, por 90 minutos."""
    bs = pitch.bin_statistic(d.start_x, d.start_y, d[col].fillna(0.0), statistic="sum", bins=bins)
    bs["statistic"] = bs["statistic"] / minutes * 90
    return bs


def draw_zones(pitch, fig, ax, d, col, minutes, bins):
    """Mapa de valor por zona com escala própria (simétrica em torno de zero) e barra de cor."""
    z = zone_values(pitch, d, col, minutes, bins)
    vmax = float(np.nanmax(np.abs(z["statistic"]))) or 1.0
    hm = pitch.heatmap(z, ax=ax, cmap=DIVERGING, vmin=-vmax, vmax=vmax, edgecolors=SURFACE,
                       linewidth=.6, zorder=1)
    cb = fig.colorbar(hm, ax=ax, orientation="horizontal", fraction=.045, pad=.02, shrink=.62, aspect=34)
    cb.outline.set_visible(False)
    cb.set_ticks([-vmax, 0, vmax])
    cb.ax.set_xticklabels([br(-vmax, 3), "0", br(vmax, 3, sign=True)])
    cb.ax.tick_params(labelsize=8, colors=INK2, length=0, pad=2)


def panel_title(ax, model, d, col, minutes):
    n, k = len(d), int(d[col].notna().sum())
    p90 = d[col].sum() / minutes * 90
    ax.set_title(f"{model}: {br(p90, 3, sign=True)} por 90 min\n"
                 f"{k} de {n} ações valoradas ({br(100 * k / max(n, 1), 0)}%)",
                 fontsize=9.5, color=INK2, pad=4, linespacing=1.35)


def header(r, papel, n_total):
    mins = f"{int(r.minutes):,}".replace(",", ".")
    return (f"{papel}: {r.display}  |  {mins} min  |  "
            f"posto xT {r.rank_xt}º, posto VAEP {r.rank_vaep}º (de {n_total})")


def legend_actions(sf):
    h = [Line2D([], [], color=POS, lw=2.2, label="valor positivo"),
         Line2D([], [], color=NEG, lw=2.2, label="valor negativo"),
         Line2D([], [], color=MUTED, lw=0, marker="*", ms=11, label="finalização"),
         Line2D([], [], color=MUTED, lw=0, marker="s", ms=6.5, label="ação defensiva"),
         Line2D([], [], color=MUTED, lw=0, marker="o", ms=6.5, label="outra ação sem deslocamento")]
    sf.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=9, labelcolor=INK2,
              bbox_to_anchor=(.5, 1.0), handletextpad=.5, columnspacing=1.6)


NOTE_ACTIONS = ("Os dois times atacam da esquerda para a direita. "
                "Em cada campo, as {n} ações de maior valor absoluto segundo o modelo.")
NOTE_ZONES = ("Os dois times atacam da esquerda para a direita. Valor somado na zona de origem da ação, "
              "por 90 min; azul = ganho, laranja = perda. Cada campo tem escala própria.")


def fig_panel(chosen, kind, top_n, bins, fname, n_total):
    """Painel 3 x 2: linhas = posições, colunas = xT e VAEP. kind = 'acoes' ou 'zonas'."""
    pitch = new_pitch()
    n = len(chosen)
    row_h = 3.55 if kind == "acoes" else 3.95
    foot = .62 if kind == "acoes" else .34
    fig = plt.figure(figsize=(9.2, row_h * n + foot), facecolor="white")
    subs = fig.subfigures(n + 1, 1, height_ratios=[row_h] * n + [foot], hspace=0)
    for sf, (papel, r, d) in zip(subs[:n], chosen):
        sf.suptitle(header(r, papel, n_total), fontsize=10.5, color=INK, x=.02, ha="left", fontweight="bold")
        axs = sf.subplots(1, 2, gridspec_kw=dict(wspace=.04, left=.02, right=.98, top=.80, bottom=.03))
        for ax, (model, col) in zip(axs, (("xT", "xt"), ("VAEP", "vaep"))):
            pitch.draw(ax=ax)
            if kind == "acoes":
                draw_actions(pitch, ax, d, col, top_n)
            else:
                draw_zones(pitch, sf, ax, d, col, r.minutes, bins)
            panel_title(ax, model, d, col, r.minutes)
    if kind == "acoes":
        legend_actions(subs[n])
        subs[n].text(.5, .05, NOTE_ACTIONS.format(n=top_n), ha="center", va="bottom", fontsize=8.5, color=MUTED)
    else:
        subs[n].text(.5, .25, NOTE_ZONES, ha="center", va="bottom", fontsize=8.5, color=MUTED)
    fig.savefig(FIG(fname), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


def fig_single(papel, r, d, top_n, bins, fname, n_total):
    """Figura individual 2 x 2: ações (em cima) e zonas (embaixo), xT à esquerda e VAEP à direita."""
    pitch = new_pitch()
    fig = plt.figure(figsize=(11, 8.6), facecolor="white")
    top, bottom, footer = fig.subfigures(3, 1, height_ratios=[4.0, 4.0, .6], hspace=0)
    fig.suptitle(header(r, papel, n_total), fontsize=12, color=INK, x=.02, ha="left", fontweight="bold", y=.995)
    a1 = top.subplots(1, 2, gridspec_kw=dict(wspace=.04, left=.02, right=.98, top=.80, bottom=.02))
    a2 = bottom.subplots(1, 2, gridspec_kw=dict(wspace=.04, left=.02, right=.98, top=.90, bottom=.02))
    for j, (model, col) in enumerate((("xT", "xt"), ("VAEP", "vaep"))):
        pitch.draw(ax=a1[j]); draw_actions(pitch, a1[j], d, col, top_n)
        panel_title(a1[j], model, d, col, r.minutes)
        pitch.draw(ax=a2[j]); draw_zones(pitch, bottom, a2[j], d, col, r.minutes, bins)
        a2[j].set_title(f"{model}: valor por zona de origem, por 90 min (escala própria)",
                        fontsize=9.5, color=INK2, pad=4)
    legend_actions(footer)
    footer.text(.5, .05, NOTE_ACTIONS.format(n=top_n), ha="center", va="bottom", fontsize=8.5, color=MUTED)
    fig.savefig(FIG(fname), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


def by_family(d, minutes):
    g = d.groupby("familia").agg(n=("vaep", "size"), xt=("xt", lambda s: s.sum(min_count=1)),
                                 vaep=("vaep", "sum"), vaep_of=("vaep_of", "sum"), vaep_def=("vaep_def", "sum"))
    g = g.reindex(ORDER)
    g["n"] = g.n.fillna(0).astype(int)
    for c in ("n", "xt", "vaep", "vaep_of", "vaep_def"):
        g[f"{c}_p90"] = g[c] / minutes * 90
    return g


def fig_types(chosen, xt_families, fname):
    """Barras agrupadas: valor por 90 min em cada família de ação, xT x VAEP, um quadro por jogador."""
    fams = ORDER[::-1]
    tabs = [by_family(d, r.minutes) for _, r, d in chosen]
    lim = max(float(np.nanmax(np.abs(t[["xt_p90", "vaep_p90"]].to_numpy()))) for t in tabs) * 1.32
    fig, axs = plt.subplots(1, len(chosen), figsize=(11, 4.5), sharey=True, sharex=True, facecolor="white",
                            gridspec_kw=dict(wspace=.06, left=.13, right=.99, top=.80, bottom=.13))
    h, y = .36, np.arange(len(fams))
    for ax, (papel, r, _), t in zip(np.atleast_1d(axs), chosen, tabs):
        t = t.reindex(fams)
        for off, col, color in ((+h / 2 + .01, "xt_p90", C_XT), (-h / 2 - .01, "vaep_p90", C_VAEP)):
            vals = t[col].to_numpy(dtype=float)
            ax.barh(y + off, np.nan_to_num(vals), height=h, color=color, zorder=3)
            for yi, v, fam in zip(y + off, vals, fams):
                if col == "xt_p90" and fam not in xt_families:
                    ax.text(lim * .02, yi, "não valora", va="center", ha="left", fontsize=7.5,
                            color=MUTED, style="italic")
                elif np.isfinite(v) and abs(v) >= 0.005:
                    ax.text(v + np.sign(v) * lim * .02, yi, br(v, 2, sign=True), va="center",
                            ha="left" if v >= 0 else "right", fontsize=7.5, color=INK2)
        ax.axvline(0, color=MUTED, lw=.8, zorder=2)
        ax.set_xlim(-lim, lim); ax.set_yticks(y); ax.set_yticklabels(fams, fontsize=9, color=INK2)
        ax.tick_params(axis="x", labelsize=8, colors=INK2, length=0); ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(lambda v, _: br(v, 2))
        ax.grid(axis="x", color="#e9e8e4", lw=.7, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{papel}\n{r.display}", fontsize=10, color=INK, fontweight="bold", linespacing=1.3)
        ax.set_xlabel("valor por 90 min", fontsize=8.5, color=INK2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_XT, label="xT"),
                        plt.Rectangle((0, 0), 1, 1, color=C_VAEP, label="VAEP")],
               loc="upper center", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK2,
               bbox_to_anchor=(.56, 1.0), handlelength=1.2, handleheight=1.0)
    fig.savefig(FIG(fname), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return tabs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zagueiro", default="van Dijk")
    ap.add_argument("--meio", default="Modric")
    ap.add_argument("--atacante", default="Messi")
    ap.add_argument("--lista", choices=["DEF", "MID", "FWD"], help="só lista candidatos da posição e sai")
    ap.add_argument("--top-n", type=int, default=30, help="ações desenhadas em cada campo")
    ap.add_argument("--prefix", default="fig15", help="prefixo das figuras geradas")
    a = ap.parse_args()

    actions, players, meta = load_corpus()
    rk = load_rankings(players)
    if a.lista:
        list_candidates(rk, a.lista); return

    escolhidos = [(papel, pick(rk, getattr(a, arg), grupo)) for arg, papel, grupo in ROLES]
    X, _ = require_fresh_features(actions)
    ev_ids = pd.read_parquet(path("data", "processed", "split_eval.parquet")).game_id
    a_ev = subset(actions, ev_ids)
    xt, v = load_models()
    vals = value_all(a_ev, X, xt, v)

    xcfg = load("xt")
    xt_families = {FAMILY.get(t, "Outras") for t in xcfg["move_types"]}
    bins = (xcfg["grid"]["n_cols"], xcfg["grid"]["n_rows"]) if "grid" in xcfg else (xt.l, xt.w)

    chosen, resumo = [], []
    for papel, r in escolhidos:
        d = vals[vals.player_id == r.name]
        # confere se os modelos salvos são os mesmos que geraram o rankings_full.csv
        for m in ("xt", "vaep"):
            if abs(d[m].sum() - r[f"{m}_total"]) > 1e-3:
                print(f"  aviso: soma de {m} de {r.display} ({d[m].sum():.4f}) difere de rankings_full.csv "
                      f"({r[f'{m}_total']:.4f}). Rode de novo as etapas vaep e compare antes de usar as figuras.")
        chosen.append((papel, r, d))
        resumo.append({
            "papel": papel, "jogador": r.display, "nome_completo": r.player_name, "posicao": r.position,
            "minutos": int(r.minutes), "acoes": len(d), "acoes_valoradas_xt": int(d.xt.notna().sum()),
            "frac_valoradas_xt": d.xt.notna().mean(),
            "xt_p90": r.xt_p90, "posto_xt": r.rank_xt, "posto_xt_na_posicao": r.rank_xt_pos,
            "vaep_p90": r.vaep_p90, "posto_vaep": r.rank_vaep, "posto_vaep_na_posicao": r.rank_vaep_pos,
            "vaep_ofensivo_p90": d.vaep_of.sum() / r.minutes * 90,
            "vaep_defensivo_p90": d.vaep_def.sum() / r.minutes * 90,
            "jogadores_ranqueados": len(rk), "jogadores_na_posicao": int(r.n_pos),
        })

    n_total = len(rk)
    fig_panel(chosen, "acoes", a.top_n, bins, f"{a.prefix}_painel_acoes.png", n_total)
    fig_panel(chosen, "zonas", a.top_n, bins, f"{a.prefix}_painel_zonas.png", n_total)
    tabs = fig_types(chosen, xt_families, f"{a.prefix}_tipos.png")
    feitas = [f"{a.prefix}_painel_acoes.png", f"{a.prefix}_painel_zonas.png", f"{a.prefix}_tipos.png"]
    for papel, r, d in chosen:
        safe = "".join(c for c in strip_accents(r.display) if c.isalnum())[:22]
        fig_single(papel, r, d, a.top_n, bins, f"{a.prefix}_{safe}.png", n_total)
        feitas.append(f"{a.prefix}_{safe}.png")

    resumo = pd.DataFrame(resumo)
    tipos = pd.concat([t.assign(papel=papel, jogador=r.display).reset_index()
                       for (papel, r, _), t in zip(chosen, tabs)], ignore_index=True)
    tipos = tipos[["papel", "jogador", "familia", "n", "n_p90", "xt_p90", "vaep_p90", "vaep_of_p90", "vaep_def_p90"]]
    resumo.to_csv(path("outputs", "tables", "tab10_player_compare_summary.csv"), index=False)
    tipos.to_csv(path("outputs", "tables", "tab10_player_compare_types.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n== resumo ==")
    print(resumo[["papel", "jogador", "minutos", "acoes", "frac_valoradas_xt", "xt_p90", "posto_xt",
                  "vaep_p90", "posto_vaep", "vaep_ofensivo_p90", "vaep_defensivo_p90"]].round(3).to_string(index=False))
    print("\n== valor por 90 min por família de ação ==")
    print(tipos.round(3).to_string(index=False))
    print("\nfiguras em outputs/figures/:")
    for f in feitas:
        print("  ", f)
    print("tabelas em outputs/tables/: tab10_player_compare_summary.csv, tab10_player_compare_types.csv")


if __name__ == "__main__":
    main()
