"""Telecharge l'or (GC=F), le DXY et le taux reel 10 ans (FRED, DFII10) depuis 2003.
Sortie : data/or_taux_dollar.csv
"""
import io
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

DEBUT = "2003-01-01"   # la série DFII10 commence en janvier 2003
SORTIE = Path(__file__).resolve().parent / "data" / "or_taux_dollar.csv"


def jours(index):
    index = pd.DatetimeIndex(pd.to_datetime(index))
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def yahoo(ticker, nom):
    df = yf.download(ticker, start=DEBUT, progress=False, auto_adjust=False)
    if df.empty:
        raise SystemExit(f"Rien reçu pour {ticker}, réessaie dans quelques minutes.")
    serie = df["Close"]
    if isinstance(serie, pd.DataFrame):
        serie = serie.iloc[:, 0]
    serie.index = jours(serie.index)
    return serie.rename(nom)


def fred(code, nom):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", nom]
    serie = pd.to_numeric(df[nom], errors="coerce")   # jours fériés notés "."
    serie.index = jours(df["date"])
    return serie


def main():
    print("Or (GC=F)...")
    gold = yahoo("GC=F", "or")
    print("Dollar (DX-Y.NYB)...")
    dxy = yahoo("DX-Y.NYB", "dxy")
    print("Taux réel 10 ans (DFII10)...")
    taux = fred("DFII10", "taux_reel")
    df = pd.concat([gold, dxy, taux], axis=1).sort_index().dropna()
    df.index.name = "date"
    SORTIE.parent.mkdir(exist_ok=True)
    df.to_csv(SORTIE)
    print(f"\n{len(df)} jours, du {df.index[0]:%d/%m/%Y} au {df.index[-1]:%d/%m/%Y}")
    print(f"Fichier : {SORTIE}")


if __name__ == "__main__":
    main()
