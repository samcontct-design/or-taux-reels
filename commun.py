"""Chargement des donnees.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FICHIER = BASE / "data" / "or_taux_dollar.csv"
RUPTURE = "2022-01-01"   # date de rupture testée, fixée avant de regarder les résultats


def hebdo():
    """Cours du vendredi (dernier jour coté de la semaine)."""
    df = pd.read_csv(FICHIER, parse_dates=["date"], index_col="date")
    return df.resample("W-FRI").last().dropna()


def variations(w):
    """Rendement de l'or et du dollar (en %, log) et variation du taux réel (en points de %)."""
    return pd.DataFrame({
        "r_or": np.log(w["or"]).diff() * 100,
        "d_taux": w["taux_reel"].diff(),
        "r_dxy": np.log(w["dxy"]).diff() * 100,
    }).dropna()


def niveaux(w):
    return pd.DataFrame({"log_or": np.log(w["or"]), "taux": w["taux_reel"], "log_dxy": np.log(w["dxy"])})


def dossier(nom):
    d = BASE / nom
    d.mkdir(exist_ok=True)
    return d
