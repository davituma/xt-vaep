"""
Orientação das features do VAEP.

O corpus é salvo com os dois times atacando da esquerda para a direita. As
features de localização precisam manter esse referencial para a ação corrente:
uma finalização do visitante perto do gol adversário tem de aparecer perto do
gol adversário também nas features (e não espelhada para o campo de defesa).
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import socceraction.spadl as spadl
from socceraction.spadl import config as cfg

from src.models.vaep import build_features

HOME, AWAY, L, W = 10, 20, cfg.field_length, cfg.field_width


def _game():
    """Sete ações de uma partida, já no referencial do corpus (ambos atacam →)."""
    t = cfg.actiontypes.index
    rows = [  # team, tipo, start_x, start_y, end_x, end_y
        (HOME, "pass", 30.0, 30.0, 60.0, 40.0),
        (HOME, "dribble", 60.0, 40.0, 85.0, 36.0),
        (HOME, "shot", 95.0, 36.0, 105.0, 34.0),
        (AWAY, "pass", 25.0, 20.0, 55.0, 25.0),
        (AWAY, "cross", 80.0, 60.0, 96.0, 38.0),
        (AWAY, "shot", 96.0, 38.0, 105.0, 34.0),
        (HOME, "pass", 8.0, 30.0, 35.0, 50.0),
    ]
    df = pd.DataFrame(rows, columns=["team_id", "type", "start_x", "start_y", "end_x", "end_y"])
    df["game_id"], df["period_id"] = 1, 1
    df["time_seconds"] = np.arange(len(df)) * 5.0
    df["player_id"] = np.where(df.team_id == HOME, 1, 2)
    df["type_id"] = df.pop("type").map(t)
    df["result_id"] = cfg.results.index("success")
    df["bodypart_id"] = cfg.bodyparts.index("foot")
    df["action_id"] = np.arange(len(df))
    df["original_event_id"] = df.action_id.astype(str)
    return spadl.add_names(df)


def test_current_action_keeps_corpus_frame():
    a = _game()
    meta = pd.DataFrame({"game_id": [1], "home_team_id": [HOME]})
    X, _ = build_features(a, meta, nb_prev=3, horizon=10)
    for col in ("start_x", "start_y", "end_x", "end_y"):
        assert np.allclose(X[f"{col}_a0"].to_numpy(), a[col].to_numpy()), col


def test_away_shot_is_close_to_opponent_goal():
    a = _game()
    meta = pd.DataFrame({"game_id": [1], "home_team_id": [HOME]})
    X, _ = build_features(a, meta, nb_prev=3, horizon=10)
    away_shot = (a.team_id == AWAY) & (a.type_name == "shot")
    assert float(X.loc[away_shot, "start_dist_to_goal_a0"].iloc[0]) < 15


def test_opponent_previous_action_is_mirrored():
    """A ação anterior do adversário fica no referencial de quem age agora."""
    a = _game()
    meta = pd.DataFrame({"game_id": [1], "home_team_id": [HOME]})
    X, _ = build_features(a, meta, nb_prev=3, horizon=10)
    # i=3: visitante age depois do chute do mandante; i=6: mandante age depois do chute do visitante
    for i in (3, 6):
        assert np.isclose(X["start_x_a1"].iloc[i], L - a.start_x.iloc[i - 1]), i
        assert np.isclose(X["start_y_a1"].iloc[i], W - a.start_y.iloc[i - 1]), i
