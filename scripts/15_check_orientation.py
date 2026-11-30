"""
Confere a orientação das features do VAEP contra o corpus.

    python scripts/15_check_orientation.py

O corpus guarda os dois times atacando da esquerda para a direita. As features
de localização da ação corrente (start_x_a0 etc.) têm de coincidir com essas
coordenadas. Se o cache foi gerado pela versão antiga de build_features, as
ações do time visitante aparecem espelhadas (finalizações com x médio perto de
14 m em vez de 91 m). Não treina nada: só lê os arquivos, roda em segundos.
"""
import _bootstrap  # noqa: F401
import numpy as np, pandas as pd
from src.data.corpus import load_corpus
from src.models.vaep import FEATURES, FEATURES_VERSION, cached_version

actions, players, meta = load_corpus()
if not FEATURES.exists():
    raise SystemExit("cache de features ainda não existe. Rode: python scripts/04_fit_vaep.py")
X = pd.read_parquet(FEATURES, columns=["start_x_a0", "start_y_a0", "end_x_a0", "start_dist_to_goal_a0"])
if not X.index.equals(actions.index):
    raise SystemExit("o cache de features não corresponde ao corpus atual. Rode: python scripts/04_fit_vaep.py")

home = meta.set_index("game_id")["home_team_id"]
side = np.where(actions.team_id.eq(actions.game_id.map(home)), "mandante", "visitante")
shot = actions.type_name.isin(["shot", "shot_penalty", "shot_freekick"])
d = pd.DataFrame({"lado": side, "x_corpus": actions.start_x, "x_features": X.start_x_a0,
                  "dist_gol_features": X.start_dist_to_goal_a0,
                  "igual": np.isclose(actions.start_x, X.start_x_a0) & np.isclose(actions.start_y, X.start_y_a0)})

print(f"versão do cache de features: {cached_version()} (código atual: {FEATURES_VERSION})\n")
print("== finalizações: posição média de origem (m a partir do próprio gol) ==")
print(d[shot].groupby("lado").agg(n=("igual", "size"), x_corpus=("x_corpus", "mean"),
                                  x_features=("x_features", "mean"),
                                  dist_gol_features=("dist_gol_features", "mean")).round(1).to_string())
print("\n== todas as ações: fração em que a localização nas features coincide com o corpus ==")
print(d.groupby("lado").igual.mean().round(4).to_string())

ok = bool(d.igual.all())
print("\nRESULTADO:", "features coerentes com o corpus." if ok else
      "features do visitante ESPELHADAS. Regenere com: python scripts/04_fit_vaep.py --rebuild-features")
raise SystemExit(0 if ok else 1)
