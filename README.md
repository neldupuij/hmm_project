# Projet : volatilité stochastique (AUD/USD et DAX)

Reproduction de la section 4.5 de « "Exact" and Approximate Methods for Bayesian Inference: Stochastic Volatility Case Study » (Shapovalova, *Entropy*, 2021, 23, 466), avec deux méthodes MCMC : le PMH (question 1) et le RMHMC (question 2). Le bonus traite le DAX et un modèle bivarié avec la bibliothèque `particles`.

## Organisation

| Dossier | Contenu |
|---|---|
| `rendu_PMH/` | Question 1 : PMH sur l'AUD/USD |
| `rendu_RMHMC/` | Question 2 : RMHMC sur l'AUD/USD |
| `bonus/` | DAX univarié et AUD/NZD bivarié (PMMH, bibliothèque `particles`) |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Données

Taux FRED `DEXUSAL` (AUD/USD), janvier 1994 à décembre 2003 : T = 522 log-rendements hebdomadaires, centrés et réduits. Le papier annonce 519 observations ; l'écart vient de la convention de découpage des semaines. Le DAX (`^GDAXI`) et `DEXUSNZ` servent au bonus, et sont copiés dans `bonus/data/`.

## Modèle

$$y_t = \beta\, e^{h_t/2}\, \varepsilon_t, \qquad h_t = \varphi h_{t-1} + \sigma_\eta \eta_t$$

Priors du papier (éq. 52) : $(\varphi+1)/2 \sim \text{Beta}(20, 1{,}5)$ dans les deux méthodes. Le prior sur $\beta$ et sur $\sigma_\eta$ diffère : $p(\beta) \propto 1/\beta$ et $\sigma_\eta^2 \sim \text{IG}(5 ; 0{,}25)$ pour le PMH, $p(\beta) \propto e^{\beta}$ et $\sigma^2 \sim \text{Inv-}\chi^2(10, 0{,}05)$ pour le RMHMC. Ces écarts doivent être signalés si les résultats sont comparés.

## Commandes

```bash
# Question 1 : PMH
cd rendu_PMH/code
python essai_nombre_particules.py      # choix de N
python calibrer_pas_pmh.py             # choix du pas
python verifier_monte_carlo.py         # 10 chaînes finales
python validation_complementaire.py    # vérifications

# Question 2 : RMHMC
cd RMHMC/code
python test_rmhmc.py
python main_rmhmc.py --test                  # test rapide sur une seul chaine
python main_multiples_chaines.py             # 10 chaines finales

# Bonus : DAX et bivarié
cd bonus
jupyter notebook 02_bonus_dax_bivarie.ipynb 
```

Exécuter `rendu_PMH` avant le bonus : la comparaison lit `rendu_PMH/code/mesures_finales/tirages_parametres.npz`.

## Résultats

**PMH, AUD/USD** (10 chaînes × 4 000 tirages après chauffe) :

| | moyenne | IC à 95 % | R̂ | ESS |
|---|---|---|---|---|
| β | 0,935 | [0,752 ; 1,128] | 1,009 | 1 249 |
| φ | 0,941 | [0,880 ; 0,981] | 1,013 | 1 346 |
| σ_η | 0,192 | [0,143 ; 0,261] | 1,006 | 2 460 |

**RMHMC, AUD/USD** (10 chaînes × 4 000 tirages après chauffe) :

| | moyenne | IC à 95 % | R̂ | ESS total |
|---|---|---|---|---|
| β | 0,956 | [0,793 ; 1,162] | 1,001 | 3 997 |
| φ | 0,941 | [0,881 ; 0,981] | 1,001 | 4 601 |
| σ_η | 0,192 | [0,141 ; 0,263] | 1,002 | 1 882 |

Les deux méthodes donnent des moyennes proches pour φ et σ_η. Les ESS ne sont pas directement comparables : les estimateurs et les coûts de calcul diffèrent (voir `rendu_RMHMC/README.md`).

**Bonus, DAX** (bootstrap, N = 512, 10 chaînes × 5 000) : β = 0,901, φ = 0,959, σ_η = 0,179 ; R̂ ≤ 1,011, ESS > 2 000.

**Bonus, AUD/NZD bivarié** (bootstrap, N = 1 024, 4 chaînes × 12 000) : ρ = 0,745 ; R̂ ≤ 1,021. Le premier passage (section B.4) n'a pas convergé et sert de pilote au second (section B.5).

## Limites

- **PMH** : filtre guidé et non filtre auxiliaire complet du papier ; le PMH reste exact avec tout estimateur sans biais.
- **RMHMC** : métrique bloc-diagonale (couplage `h`–`θ` ignoré), corrections de l'article documentées dans `sv_geometry.py`, initialisation choisie par essais. La validation et le calibrage doivent être confirmés avant d'interpréter les résultats.
- **Standardisation** : les rendements sont centrés et réduits, ce que l'article ne précise pas dans les extraits consultés.
- **Temps de calcul** : PMH d'environ 330 s sur 2 cœurs pour 10 chaînes ; bonus complet de 4 à 5 h.

## Références

- Shapovalova, Y. (2021). « "Exact" and Approximate Methods for Bayesian Inference: Stochastic Volatility Case Study ». *Entropy*, 23, 466.
- Girolami, M. & Calderhead, B. (2011). Riemann manifold Langevin and Hamiltonian Monte Carlo methods. *JRSS-B*, 73, 123–214.