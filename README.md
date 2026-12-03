# Or, taux réels et dollar

Projet perso (M2 IFMA, Sorbonne Université).

On lit partout que l'or baisse quand les taux réels américains montent, et quand le dollar monte.
J'ai voulu vérifier si ça tient encore depuis 2022 et si on peut en faire une stratégie.

Données du 2 janvier 2003 au 1er décembre 2026, en hebdomadaire (clôture du vendredi) :
- or : future COMEX, ticker GC=F sur Yahoo Finance
- dollar : indice DXY (Yahoo)
- taux réel : TIPS 10 ans, série DFII10 de la FRED

## Fichiers

- `sensibilites.py` : régressions des rendements de l'or sur la variation du taux réel et le rendement du dollar, bêtas glissants sur 52 semaines, test de Chow en janvier 2022
- `cointegration.py` : test d'Engle-Granger sur les niveaux
- `strategie.py` : backtest d'une stratégie de retour à la moyenne (z-score)
- `tests.py` : vérifie que le backtest n'utilise pas de données futures
- `telecharger.py` : récupère les données

## Résultats

### Sensibilités

| Période | Bêta taux réel (t) | Bêta dollar (t) | R2 |
| --- | --- | --- | --- |
| 2003-2026 | -3,35 (-3,2) | -0,99 (-12,6) | 0,24 |
| 2003-2021 | -3,52 (-2,7) | -1,00 (-11,6) | 0,26 |
| 2022-2026 | -3,04 (-2,1) | -0,89 (-4,9) | 0,14 |

Bêta taux réel = variation de l'or en % pour +1 point de taux réel dans la semaine. Donc +10 pb de
taux réel, c'est environ -0,3 % sur l'or. Et +1 % sur le dollar, c'est environ -1 % sur l'or.
Les t sont calculés avec des écarts-types de Newey-West (4 retards).

Le test de Chow avec une rupture en janvier 2022 ne rejette pas la stabilité (F = 0,87, p = 0,45).
Mais c'est parce que la période d'avant mélange des régimes très différents. Sur les bêtas glissants
on voit que la sensibilité au taux réel était bien plus forte juste avant 2022. Si je compare
seulement 2017-2021 et 2022-2026, le bêta passe de -11,6 (R2 0,52) à -3,0 (R2 0,14), et la
différence est significative (t = 4,6). J'ai fait cette comparaison après avoir vu le graphique,
donc elle est à prendre avec prudence.

![betas glissants](figures/betas_glissants.png)

### Cointégration

Pas de cointégration entre l'or, le taux réel et le dollar : stat d'Engle-Granger de -1,44
(p = 0,91) sur 2003-2026 et -2,49 (p = 0,49) sur 2003-2021, pour un seuil à 5 % de -3,75.
Sur des fenêtres glissantes de 5 ans, le test n'est significatif que dans 7 % des cas.

Fin 2021 l'or était à 1 829 $ avec un taux réel à -1,04 %. Début décembre 2026 il est à 3 628 $
avec un taux réel à +2,88 %.

![or et taux reel](figures/or_contre_taux_reel.png)

### Stratégie

Chaque vendredi je régresse le log de l'or sur le taux réel et le log du dollar sur les 260
dernières semaines, et je calcule le z-score de l'écart. Achat si z < -2, vente si z > 2, sortie
quand z repasse par 0. La position est tenue la semaine suivante, avec 5 pb de coût par
transaction. J'ai fixé ces règles avant de lancer le test. Deux versions : avec filtre (on n'entre
que si Engle-Granger est significatif sur la fenêtre) et sans filtre.

Test de décembre 2007 à décembre 2026 :

| | Rendement annuel | Volatilité | Sharpe | Perte max |
| --- | --- | --- | --- | --- |
| Achat de l'or | 8,2 % | 17,8 % | 0,44 | -43,6 % |
| Z-score avec filtre | 0,5 % | 2,8 % | 0,16 | -10,7 % |
| Z-score sans filtre | -9,0 % | 15,0 % | -0,63 | -88,4 % |

La stratégie ne marche pas. Avec le filtre elle ne prend qu'une position en 19 ans. Sans le
filtre elle vend l'or quand il paraît trop cher par rapport au modèle, et l'écart continue de
grandir : Sharpe de -0,57 sur 2008-2021 et de -0,75 sur 2022-2026.

J'ai essayé ensuite d'autres réglages (fenêtres de 3, 5 et 10 ans, seuils de 1,5 et 2) : le Sharpe
reste entre -0,49 et -0,63 sur 2012-2026. Les coûts ne changent presque rien (-0,63 sans coût).

![strategie](figures/strategie.png)

En résumé : l'or réagit bien aux taux réels et au dollar d'une semaine sur l'autre, moins
qu'avant depuis 2022, mais il n'y a pas de relation stable en niveau, donc rien qui justifie de
parier sur un retour à la moyenne.

## Lancer

```
python3 -m pip install -r requirements.txt
python3 sensibilites.py
python3 cointegration.py
python3 strategie.py
python3 tests.py
```

## Limites

- GC=F est le contrat le plus proche, raccordé par Yahoo, donc il y a des petits sauts aux changements de contrat
- je ne compte ni les appels de marge ni le coût de la vente à découvert
- la stratégie ne trade que l'or, pas un panier or / taux / dollar
- Engle-Granger a peu de puissance sur 5 ans
- une seule stratégie testée, c'est loin de montrer qu'aucune ne marche
