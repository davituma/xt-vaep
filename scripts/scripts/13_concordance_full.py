"""
Completa a tabela de concordância (seção 2.3.4) com as três métricas e o
intervalo de confiança para TODAS as comparações, usando o mesmo código do
projeto (src/evaluation/stability.py) sobre outputs/tables/rankings_full.csv.

Uso (na raiz do repositório):
    python scripts/13_concordance_full.py
Saída: outputs/tables/tab04_concordance_full.csv e tab04d_spearman_matrix.csv
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.stability import compare, spearman  # noqa: E402

K, N_BOOT, SEED = 20, 500, 42   # mesmos valores de configs/stability.yaml
df = pd.read_csv(ROOT / "outputs" / "tables" / "rankings_full.csv", index_col=0)

cols = {"xT": "xt_p90", "VAEP": "vaep_p90", "gols+assist": "ga_p90",
        "chutes": "shots_p90", "volume": "volume_p90"}
pairs = [("xT", "VAEP"), ("VAEP", "gols+assist"), ("xT", "gols+assist"),
         ("VAEP", "chutes"), ("xT", "chutes"), ("VAEP", "volume"), ("xT", "volume")]
rows = {f"{a} vs {b}": compare(df[cols[a]], df[cols[b]], K, N_BOOT, SEED) for a, b in pairs}
tab = pd.DataFrame(rows).T
out = ROOT / "outputs" / "tables"
if "--no-write" not in sys.argv:
    tab.to_csv(out / "tab04_concordance_full.csv")
print(tab.round(3).to_string())

names = list(cols)
mat = pd.DataFrame([[spearman(df[cols[a]], df[cols[b]]) for b in names] for a in names],
                   index=names, columns=names)
if "--no-write" not in sys.argv:
    mat.to_csv(out / "tab04d_spearman_matrix.csv")
print("\nmatriz de Spearman entre todos os rankings\n", mat.round(3).to_string())
