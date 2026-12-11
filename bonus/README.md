# Bonus : PMMH sur le DAX et modèle SV bivarié

Questions 2 et 3 du projet, traitées avec la bibliothèque `particles` (N. Chopin), avec la même démarche que `rendu_PMH/` (prior du papier, données standardisées, seuil Var(log L̂) < 0,30, échelle par MSJD, plusieurs chaînes indépendantes).

| Fichier | Contenu |
|---|---|
| `02_bonus_dax_bivarie.ipynb` | Notebook exécuté, avec toutes les sorties |
| `fiche_bonus.pdf` / `.tex` | Fiche explicative : choix, résultats, interprétation |
| `data/` | Données utilisées (DAX Yahoo `^GDAXI`, FRED `DEXUSAL` et `DEXUSNZ`) : le notebook tourne sans Internet |
| `figures_bonus/` | Figures (`.png`), résumés (`.csv`) et tirages (`.npz`), préfixés par la section du notebook |

## Relancer

```bash
pip install particles joblib pandas matplotlib scipy yfinance
cd bonus
jupyter notebook 02_bonus_dax_bivarie.ipynb
```

- `MODE_TEST = True` (cellule des réglages) : tout tourne en quelques minutes, résultats non interprétables.
- Version complète : environ 4 à 5 h sur 2 cœurs (`particles` est en Python pur et le PMMH lance des dizaines de milliers de filtres).
- La comparaison avec l'AUD/USD univarié lit `../rendu_PMH/code/mesures_finales/tirages_parametres.npz`, créé par `rendu_PMH/code/verifier_monte_carlo.py`.

## Résultats principaux

- **DAX** (bootstrap, N = 512, 10 chaînes × 5 000) : β = 0,901, φ = 0,959, σ_η = 0,179 ; R̂ ≤ 1,011, ESS > 2 000.
- **Bivarié AUD/NZD** : voir la section B.5 du notebook et la fiche (le premier passage n'a pas convergé ; il sert de pilote au second).
