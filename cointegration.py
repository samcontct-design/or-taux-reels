"""Test d'Engle-Granger sur les niveaux (log or, taux reel, log dollar), periode complete et fenetres de 5 ans.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import RUPTURE, dossier, hebdo, niveaux
from style import BLEU, ORANGE, ENCRE_2, plt

FENETRE = 260


def engle_granger(d):
    t, p, cv = coint(d["log_or"], d[["taux", "log_dxy"]], trend="c")
    m = sm.OLS(d["log_or"], sm.add_constant(d[["taux", "log_dxy"]])).fit()
    return t, p, cv, m.params


def main():
    L = niveaux(hebdo())
    lignes = []
    print("Période       stat. EG   p-value   (seuil 5 % : {:.2f})".format(engle_granger(L)[2][1]))
    for nom, d in [("2003-2026", L), ("2003-2021", L[L.index < RUPTURE])]:
        t, p, cv, params = engle_granger(d)
        lignes.append({"periode": nom, "stat": t, "p": p, "seuil_5pct": cv[1], **params.to_dict()})
        print(f"  {nom}   {t:7.2f}   {p:7.2f}")

    glissant = []
    for i in range(FENETRE, len(L) + 1):
        d = L.iloc[i - FENETRE:i]
        glissant.append((d.index[-1], coint(d["log_or"], d[["taux", "log_dxy"]], trend="c")[1]))
    glissant = pd.DataFrame(glissant, columns=["date", "p"]).set_index("date")
    part = (glissant["p"] < 0.05).mean()
    print(f"\nFenêtres de 5 ans où le test conclut à une cointégration (p < 5 %) : {part:.0%} sur {len(glissant)}")

    for date in ("2021-12-31", L.index[-1]):
        r = L.loc[:date].iloc[-1]
        print(f"{L.loc[:date].index[-1]:%m/%Y} : or à {np.exp(r['log_or']):5.0f} $, taux réel 10 ans à {r['taux']:+.2f} %")

    res = dossier("resultats")
    pd.DataFrame(lignes).to_csv(res / "cointegration.csv", index=False)
    glissant.to_csv(res / "cointegration_glissante.csv")
    graphique(L)
    print("\nFichiers écrits : resultats/cointegration.csv, resultats/cointegration_glissante.csv, figures/or_contre_taux_reel.png")


def graphique(L):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    avant, apres = L[L.index < RUPTURE], L[L.index >= RUPTURE]
    ax.scatter(avant["taux"], np.exp(avant["log_or"]), s=9, color=BLEU, alpha=0.55, linewidths=0, label="2003-2021")
    ax.scatter(apres["taux"], np.exp(apres["log_or"]), s=9, color=ORANGE, alpha=0.75, linewidths=0, label="2022-2026")
    ax.set_yscale("log")
    ax.set_yticks([300, 500, 1000, 2000, 4000])
    ax.set_yticklabels(["300", "500", "1 000", "2 000", "4 000"])
    ax.set_xlabel("Taux réel américain à 10 ans (TIPS, %)")
    ax.set_ylabel("Or, $ par once (échelle log)")
    ax.set_title("Or et taux réel 10 ans, cours hebdomadaires")
    ax.legend(loc="upper right", markerscale=2)
    fig.tight_layout()
    fig.savefig(dossier("figures") / "or_contre_taux_reel.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
