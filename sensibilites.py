"""Regressions hebdo de l'or sur le taux reel et le dollar, betas glissants 52 semaines, test de Chow (janvier 2022).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import RUPTURE, dossier, hebdo, variations
from style import BLEU, ORANGE, ENCRE_2, plt

X_COLS = ["d_taux", "r_dxy"]


def regression(d):
    return sm.OLS(d["r_or"], sm.add_constant(d[X_COLS])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})


def chow(x):
    """Test de Chow classique : mêmes coefficients avant et après la rupture ?"""
    ssr = lambda d: sm.OLS(d["r_or"], sm.add_constant(d[X_COLS])).fit().ssr
    avant, apres = x[x.index < RUPTURE], x[x.index >= RUPTURE]
    k, n = 3, len(x)
    F = ((ssr(x) - ssr(avant) - ssr(apres)) / k) / ((ssr(avant) + ssr(apres)) / (n - 2 * k))
    return F, 1 - stats.f.cdf(F, k, n - 2 * k)


def chow_robuste(x):
    """Même question, avec des indicatrices de période et une statistique de Wald robuste (Newey-West)."""
    X = sm.add_constant(x[X_COLS])
    D = (x.index >= RUPTURE).astype(float)
    X["D"], X["D_taux"], X["D_dxy"] = D, D * x["d_taux"], D * x["r_dxy"]
    m = sm.OLS(x["r_or"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    w = m.wald_test("D = 0, D_taux = 0, D_dxy = 0", scalar=True)
    return float(w.statistic), float(w.pvalue)


def glissant(x, n=52):
    lignes = []
    for i in range(n, len(x) + 1):
        d = x.iloc[i - n:i]
        m = sm.OLS(d["r_or"], sm.add_constant(d[X_COLS])).fit()
        lignes.append((d.index[-1], m.params["d_taux"], m.params["r_dxy"], m.rsquared))
    return pd.DataFrame(lignes, columns=["date", "beta_taux", "beta_dxy", "r2"]).set_index("date")


def main():
    x = variations(hebdo())
    print(f"{len(x)} semaines, du {x.index[0]:%d/%m/%Y} au {x.index[-1]:%d/%m/%Y}\n")

    lignes = []
    print("Période        semaines  bêta taux (t)   bêta dollar (t)   R²")
    for nom, d in [("2003-2026", x), ("avant 2022", x[x.index < RUPTURE]), ("depuis 2022", x[x.index >= RUPTURE])]:
        m = regression(d)
        lignes.append({"periode": nom, "semaines": len(d), "beta_taux": m.params["d_taux"], "t_taux": m.tvalues["d_taux"],
                       "beta_dxy": m.params["r_dxy"], "t_dxy": m.tvalues["r_dxy"], "r2": m.rsquared})
        print(f"  {nom:12s} {len(d):8d}  {m.params['d_taux']:6.2f} ({m.tvalues['d_taux']:5.1f})"
              f"   {m.params['r_dxy']:6.2f} ({m.tvalues['r_dxy']:5.1f})   {m.rsquared:.2f}")
    print("\n(bêta taux : variation de l'or en % pour +1 point de taux réel dans la semaine ;"
          " bêta dollar : variation de l'or en % pour +1 % sur le dollar)")

    F, p = chow(x)
    W, pw = chow_robuste(x)
    print(f"\nTest de Chow (rupture en janvier 2022) : F = {F:.2f}, p = {p:.2f}")
    print(f"Version robuste (Wald, Newey-West)     : chi2 = {W:.2f}, p = {pw:.2f}")

    # comparaison complémentaire, choisie après coup : 5 ans avant contre 5 ans après la rupture
    court = x.loc["2017-01-01":]
    print("\nComplément (fenêtre choisie après avoir vu les bêtas glissants) : 2017-2021 contre 2022-2026")
    for nom, d in [("2017-2021", court[court.index < RUPTURE]), ("2022-2026", court[court.index >= RUPTURE])]:
        m = regression(d)
        lignes.append({"periode": nom, "semaines": len(d), "beta_taux": m.params["d_taux"], "t_taux": m.tvalues["d_taux"],
                       "beta_dxy": m.params["r_dxy"], "t_dxy": m.tvalues["r_dxy"], "r2": m.rsquared})
        print(f"  {nom:12s} {len(d):8d}  {m.params['d_taux']:6.2f} ({m.tvalues['d_taux']:5.1f})"
              f"   {m.params['r_dxy']:6.2f} ({m.tvalues['r_dxy']:5.1f})   {m.rsquared:.2f}")
    W5, pw5 = chow_robuste(court)
    print(f"  Wald robuste : chi2 = {W5:.1f}, p = {pw5:.1e}")

    g = glissant(x)
    an = g.groupby(g.index.year).mean()
    print("\nBêtas sur 52 semaines glissantes, moyenne par année :")
    for annee in (2012, 2017, 2020, 2021, 2022, 2023, 2024, 2025, 2026):
        if annee in an.index:
            r = an.loc[annee]
            print(f"  {annee}  bêta taux {r['beta_taux']:6.2f}   bêta dollar {r['beta_dxy']:5.2f}   R² {r['r2']:.2f}")

    res = dossier("resultats")
    pd.DataFrame(lignes).to_csv(res / "regressions.csv", index=False)
    g.to_csv(res / "betas_glissants.csv")
    pd.DataFrame([{"test": "Chow 2003-2026", "stat": F, "p": p}, {"test": "Wald robuste 2003-2026", "stat": W, "p": pw},
                  {"test": "Wald robuste 2017-2026 (complément)", "stat": W5, "p": pw5}]).to_csv(res / "chow.csv", index=False)
    graphique(g)
    print("\nFichiers écrits : resultats/regressions.csv, resultats/chow.csv, resultats/betas_glissants.csv, figures/betas_glissants.png")


def graphique(g):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, col, couleur, titre in ((axes[0], "beta_taux", BLEU, "Bêta au taux réel (% d'or pour +1 point de taux)"),
                                    (axes[1], "beta_dxy", ORANGE, "Bêta au dollar (% d'or pour +1 % de dollar)")):
        ax.plot(g.index, g[col], color=couleur, lw=1.4)
        ax.axhline(0, color=ENCRE_2, lw=0.6)
        ax.axvline(pd.Timestamp(RUPTURE), color=ENCRE_2, lw=0.8, ls="--")
        ax.set_title(titre)
    axes[1].text(pd.Timestamp(RUPTURE), axes[1].get_ylim()[0], " 2022", color=ENCRE_2, fontsize=8.5, va="bottom")
    fig.suptitle("Sensibilités de l'or sur 52 semaines glissantes", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(dossier("figures") / "betas_glissants.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
