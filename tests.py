"""Tests du backtest : pas de donnees futures dans le signal, decalage des positions, couts.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import hebdo, niveaux
from strategie import positions, rendements, signaux

L = niveaux(hebdo())

# 1. biais d'anticipation
complet = signaux(L, 260, avec_test=False)
for coupure in ("2012-06-29", "2019-03-29", "2023-09-29"):
    tronque = signaux(L.loc[:coupure], 260, avec_test=False)
    ecart = (complet.loc[tronque.index, "z"] - tronque["z"]).abs().max()
    assert ecart < 1e-10, (coupure, ecart)
print("1. Signaux identiques avec ou sans les données futures (3 dates de coupure)")

# 2. décalage d'une semaine
dates = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
pos = pd.Series([0, 1, 1, 0, -1, 0], index=dates)
r = pd.Series([0.0, 0.01, 0.02, -0.03, 0.04, -0.05], index=dates)
s, p = rendements(pos, r, 0.0)
assert np.allclose(s.to_numpy(), [0, 0, 0.02, -0.03, 0, 0.05])
print("2. Position du vendredi appliquée au rendement de la semaine suivante")

# 3. coûts
s, _ = rendements(pd.Series([0, 1, 0, 0], index=dates[:4]), pd.Series(0.0, index=dates[:4]), 0.001)
assert np.isclose(s.sum(), -0.002)
print("3. Coût payé à l'ouverture et à la fermeture")

# règles de position
sig = pd.DataFrame({"z": [0.5, -2.5, -1.0, 0.2, 2.4, 1.0, -0.1], "p": [0.01] * 7})
assert positions(sig, 2.0, True).tolist() == [0, 1, 1, 0, -1, -1, 0]
assert positions(sig.assign(p=0.5), 2.0, True).tolist() == [0] * 7
print("4. Règles d'entrée, de sortie et de filtre respectées")
print("Tous les tests passent.")
