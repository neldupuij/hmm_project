# RMHMC sur la volatilité stochastique (AUD/USD)

Question 2 : reproduction de l'algorithme RMHMC conjoint de la section 4.5 de l'article, sur les rendements hebdomadaires AUD/USD, pour le même modèle que la question 1.

## Données

Taux FRED `DEXUSAL` (copie dans `rhmc/aud_usd_fred.csv`), janvier 1994 à décembre 2003. Dernier cours de chaque semaine, log-rendements centrés et réduits : T = 522. Le papier annonce 519 observations ; l'écart vient de la convention de découpage des semaines. La réduction ne change que l'échelle de β.

## Modèle et prior

$$y_t = \beta\, e^{h_t/2}\, \varepsilon_t, \qquad h_t = \varphi h_{t-1} + \sigma \eta_t$$

avec $h_1 \sim \mathcal N(0, \sigma^2/(1-\varphi^2))$ et les priors de l'équation (52) : $p(\beta) \propto e^{\beta}$, $(\varphi+1)/2 \sim \text{Beta}(20, 1{,}5)$, $\sigma^2 \sim \text{Inv-}\chi^2(10, 0{,}05)$.

Ce prior sur β diffère de celui de la question 1 ($p(\beta) \propto 1/\beta$) : il faut le signaler dans le mémoire si les deux résultats sont comparés.

## Espace de travail

L'état est $q = [h_0, \dots, h_{T-1}, \log\beta, \operatorname{atanh}\varphi, \log\sigma]$, de dimension $T+3$. Le Jacobien de la transformation est inclus dans la cible.

## Scripts

| Fichier | Rôle |
|---|---|
| `sv_geometry.py` | espace libre, métrique $G(q)$ et ses dérivées, au format bande |
| `sv_model.py` | log-cible conjointe et gradient |
| `integrator.py` | leapfrog implicite (éq. 44-46), énergie (éq. 42), compteur `DIAG` |
| `rmhmc.py` | boucle MCMC et test de Metropolis |
| `donnees.py` | chargement des données et état initial |
| `eval_table.py`, `eval_fig.py` | ESS mono-chaîne et figures |
| `main.py` | une chaîne |
| `main_multi.py` | dix chaînes, R̂, ESS, figures |
| `test_rmhmc.py` | tests de validation |

## Commandes

```bash
pip install numpy pandas scipy matplotlib
cd rendu_RMHMC/code
python test_rmhmc.py                  # validation (à lancer en premier)
python main.py --iters 5000 --burn-in 1000 --eps 0.05 --nb-pas 20 --graine 0
python main_multi.py --iterations 5000 --chauffe 1000 --processus \
    --eps 0.3 --nb-pas 10 --n-fp 20 --tol 1e-7
```

Les sorties sont écrites dans `resultats/multiples_rmhmc/`.

## Résultats (10 chaînes × 4 000 tirages après chauffe)

Départs dispersés sur une grille de (β, φ, σ), graines 600 à 609.

| | moyenne | IC à 95 % | R̂ | ESS total | ESS moyen par chaîne |
|---|---|---|---|---|---|
| β | 0,956 | [0,793 ; 1,162] | 1,001 | 3 997 | 400 |
| φ | 0,941 | [0,881 ; 0,981] | 1,001 | 4 601 | 460 |
| σ_η | 0,192 | [0,141 ; 0,263] | 1,002 | 1 882 | 188 |

L'écart-type des moyennes entre chaînes (0,004 ; 0,001 ; 0,002) est très petit devant l'écart-type a posteriori (0,093 ; 0,026 ; 0,031) : la variabilité Monte Carlo est négligeable.

Temps et acceptation : *à compléter* (`duree` et `acceptation` des dix chaînes, lus dans `diagnostics_par_chaine.csv`).

### Comparaison avec le PMH (question 1)

| | PMH moyenne | RMHMC moyenne | PMH ESS total | RMHMC ESS total |
|---|---|---|---|---|
| β | 0,935 | 0,956 | 1 249 | 3 997 |
| φ | 0,941 | 0,941 | 1 346 | 4 601 |
| σ_η | 0,192 | 0,192 | 2 460 | 1 882 |

Précautions avant de conclure :

- **Coût** : le RMHMC fait environ `nb_pas + 1` évaluations de gradient par itération, le PMH un filtre par itération. Un ESS plus élevé ne suffit pas : il faut le rapporter au temps de calcul, comme dans l'article.
- **Estimateurs différents** : le PMH utilise le R̂ scindé normalisé par rangs et l'ESS de Vehtari et al. ; ici le R̂ est le Gelman-Rubin classique et l'ESS est `calculer_ess_mono`. Les valeurs ne sont pas directement comparables.
- **Prior sur β** : `exp(β)` pour le RMHMC, `1/β` pour le PMH. L'écart sur β (0,956 contre 0,935) peut venir en partie de là.

## Points à connaître

- **Calibrage** : `eps` et `nb_pas` se choisissent à partir de `|dH|` et de `DIAG` (causes de rejet), pas seulement de l'acceptation. La longueur de trajectoire $L = \text{eps} \times \text{nb\_pas}$ est le paramètre le plus sensible. Les valeurs ci-dessus correspondent à $L = 3$.
- **Validation** : les résultats ne valent que si `test_rmhmc.py` passe, en particulier le test de gradient de H et la métrique. *À confirmer.*
- **Initialisation** : `(β, φ, σ) = (0,90 ; 0,95 ; 0,24)` a été choisi par essais, ce n'est pas une valeur de l'article. Les dix chaînes partent de points dispersés, ce qui donne un premier contrôle, mais pas une étude complète de sensibilité.
- **Écarts avec l'article** : correction de `g23` (`2φa/σ` au lieu de `2φa/σ³`), coefficient 8 au lieu de 6 dans `∂g22/∂φ`, et terme `+½` sur la diagonale latente (espérance de la hessienne d'observation). Ces points sont documentés dans `sv_geometry.py`. Le premier reste à valider par Monte Carlo.
- **Métrique bloc-diagonale** : le couplage entre `h` et `θ` est ignoré.

## Références

- Girolami, M. & Calderhead, B. (2011). Riemann manifold Langevin and Hamiltonian Monte Carlo methods. *JRSS-B*, 73, 123–214.
- Shapovalova, Y. (2021). « "Exact" and Approximate Methods for Bayesian Inference: Stochastic Volatility Case Study ». *Entropy*, 23, 466.