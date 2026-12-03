"""Backtest du retour a la moyenne sur l'ecart or / modele (taux reel + dollar).

Chaque vendredi : regression sur les 260 dernieres semaines, z-score de l'ecart.
Achat si z < -2, vente si z > 2, sortie a 0. Position tenue la semaine suivante, 5 pb par transaction.
Avec filtre : on n'entre que si Engle-Granger donne p < 5 % sur la fenetre.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import dossier, hebdo, niveaux
from style import BLEU, ORANGE, VERT, ENCRE_2, plt

FENETRE, ENTREE, SORTIE, COUT = 260, 2.0, 0.0, 0.0005


def signaux(L, fenetre, avec_test=True):
    lignes = []
    for i in range(fenetre, len(L) + 1):
        d = L.iloc[i - fenetre:i]
        m = sm.OLS(d["log_or"], sm.add_constant(d[["taux", "log_dxy"]])).fit()
        e = m.resid
        z = (e.iloc[-1] - e.mean()) / e.std()
        p = coint(d["log_or"], d[["taux", "log_dxy"]], trend="c")[1] if avec_test else np.nan
        lignes.append((d.index[-1], z, p))
    return pd.DataFrame(lignes, columns=["date", "z", "p"]).set_index("date")


def positions(sig, entree, filtre):
    pos, sortie = 0, []
    for _, r in sig.iterrows():
        if pos == 0:
            permis = (r["p"] < 0.05) if filtre else True
            if permis and r["z"] < -entree:
                pos = 1
            elif permis and r["z"] > entree:
                pos = -1
        elif (pos == 1 and r["z"] >= SORTIE) or (pos == -1 and r["z"] <= SORTIE):
            pos = 0
        sortie.append(pos)
    return pd.Series(sortie, index=sig.index)


def rendements(pos, r_or, cout):
    """Rendement hebdomadaire (log) : position du vendredi précédent, moins les coûts de transaction."""
    p = pos.shift(1).fillna(0)
    r = r_or.reindex(p.index)
    rotation = p.diff().abs().fillna(p.abs())
    return p * r - cout * rotation, p


def statistiques(x):
    if x.std() == 0:
        return {"rendement_annuel": 0.0, "volatilite": 0.0, "sharpe": np.nan, "perte_max": 0.0}
    courbe = np.exp(x.cumsum())
    return {"rendement_annuel": np.expm1(x.mean() * 52), "volatilite": x.std() * np.sqrt(52),
            "sharpe": x.mean() / x.std() * np.sqrt(52), "perte_max": (courbe / courbe.cummax() - 1).min()}


def ligne(nom, s):
    st = statistiques(s)
    sharpe = "  n.d." if np.isnan(st["sharpe"]) else f"{st['sharpe']:6.2f}"
    print(f"  {nom:26s} {st['rendement_annuel']:7.1%}  {st['volatilite']:6.1%}  {sharpe}  {st['perte_max']:7.1%}")
    return st


def main():
    w = hebdo()
    L = niveaux(w)
    r_or = L["log_or"].diff()
    sig = signaux(L, FENETRE)
    debut, fin = sig.index[0], sig.index[-1]
    print(f"Période de test : {debut:%d/%m/%Y} - {fin:%d/%m/%Y} ({len(sig) - 1} semaines), "
          f"chaque signal n'utilise que les 260 semaines précédentes")
    print(f"Fenêtres où le test d'Engle-Granger conclut à une cointégration : {(sig['p'] < 0.05).mean():.0%}\n")

    resultats, courbes = [], {}
    sig_dates = sig.index[1:]   # premiere semaine : pas encore de position possible
    bh = r_or.reindex(sig_dates)
    print("Stratégie                  rend./an     vol.  Sharpe  perte max")
    st = ligne("Achat-conservation de l'or", bh)
    resultats.append({"strategie": "achat-conservation", "periode": "complete", "transactions": 1, "exposition": 1.0, **st})
    courbes["Achat-conservation de l'or"] = bh
    for nom, filtre in (("Z-score avec filtre EG", True), ("Z-score sans filtre", False)):
        s, p = rendements(positions(sig, ENTREE, filtre), r_or, COUT)
        s, p = s.loc[sig_dates], p.loc[sig_dates]
        n = int(((p != 0) & (p.shift(1).fillna(0) == 0)).sum())
        st = ligne(nom, s)
        print(f"  {'':26s} {n} position(s) ouverte(s), investi {(p != 0).mean():.0%} du temps")
        resultats.append({"strategie": nom, "periode": "complete", "transactions": n, "exposition": (p != 0).mean(), **st})
        courbes[nom] = s
        for a, b in (("2008", "2021"), ("2022", "2026")):
            st = statistiques(s.loc[a:b])
            resultats.append({"strategie": nom, "periode": f"{a}-{b}", **st})
    for a, b in (("2008", "2021"), ("2022", "2026")):
        resultats.append({"strategie": "achat-conservation", "periode": f"{a}-{b}", **statistiques(bh.loc[a:b])})

    print("\nPar sous-période (Sharpe / perte max) :")
    for a, b in (("2008", "2021"), ("2022", "2026")):
        cellules = []
        for nom, s in courbes.items():
            st = statistiques(s.loc[a:b])
            sh = "n.d." if np.isnan(st["sharpe"]) else f"{st['sharpe']:.2f}"
            cellules.append(f"{nom} {sh} / {st['perte_max']:.0%}")
        print(f"  {a}-{b} : " + " | ".join(cellules))

    print("\nCoûts de transaction (version sans filtre) :")
    pos_sf = positions(sig, ENTREE, False)
    for c in (0.0, 0.0005, 0.001):
        st = statistiques(rendements(pos_sf, r_or, c)[0].loc[sig_dates])
        print(f"  {c * 1e4:4.0f} pb : Sharpe {st['sharpe']:.2f}")

    print("\nRobustesse (version sans filtre, ajoutée après le test principal) :")
    robu, series = [], {}
    for fen in (156, 260, 520):
        s_fen = signaux(L, fen, avec_test=False)
        for ent in (1.5, 2.0):
            series[(fen, ent)] = rendements(positions(s_fen, ent, False), r_or, COUT)[0]
    commun = max(x.index[1] for x in series.values())   # même période pour toutes les variantes
    for (fen, ent), s in series.items():
        st = statistiques(s.loc[commun:])
        robu.append({"fenetre": fen, "seuil": ent, "debut": commun.date(), **st})
        print(f"  fenêtre {fen} semaines, seuil {ent} : Sharpe {st['sharpe']:5.2f}, perte max {st['perte_max']:.0%}")
    st_bh = statistiques(bh.loc[commun:])
    print(f"  (période commune à partir du {commun:%d/%m/%Y} ; achat-conservation sur cette période : "
          f"Sharpe {st_bh['sharpe']:.2f}, perte max {st_bh['perte_max']:.0%})")

    res = dossier("resultats")
    pd.DataFrame(resultats).to_csv(res / "strategie.csv", index=False)
    pd.DataFrame(robu).to_csv(res / "robustesse.csv", index=False)
    sig.to_csv(res / "signaux.csv")
    graphique(courbes)
    print("\nFichiers écrits : resultats/strategie.csv, resultats/robustesse.csv, resultats/signaux.csv, figures/strategie.png")


def graphique(courbes):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    couleurs = {"Achat-conservation de l'or": ORANGE, "Z-score avec filtre EG": VERT, "Z-score sans filtre": BLEU}
    for nom, s in courbes.items():
        ax.plot(s.index, np.exp(s.cumsum()), color=couleurs[nom], lw=1.6, label=nom)
    ax.axhline(1, color=ENCRE_2, lw=0.6)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["0,1", "0,25", "0,5", "1", "2", "4"])
    ax.set_ylabel("Valeur de 1 $ investi (échelle log)")
    ax.set_title("Stratégie de retour à la moyenne contre achat-conservation, coûts inclus")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(dossier("figures") / "strategie.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
