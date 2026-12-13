# Question 1 : PMH sur l'AUD/USD

Reproduction de l'algorithme PMH du papier (Shapovalova, 2021) sur les rendements hebdomadaires AUD/USD.

## Données

Taux FRED `DEXUSAL` (copie dans `rhmc/aud_usd_fred.csv`), janvier 1994 à décembre 2003. Dernier cours de chaque semaine (mardi), log-rendements centrés et réduits : T = 522. Le papier annonce 519 observations « mean corrected » : l'écart vient de la convention de découpage des semaines. La réduction ne change que l'échelle de β ; φ et σ_η n'en dépendent pas.

## Modèle et prior

y_t = β exp(h_t/2) ε_t, h_t = φ h_{t-1} + σ_η η_t, prior du papier : p(β) ∝ 1/β, (φ+1)/2 ~ Beta(20 ; 1,5), σ_η² ~ IG(5 ; 0,25). Le changement de variable σ_η² → σ_η (jacobien 2σ_η) est pris en compte dans `pmh.py`.

## Scripts, dans l'ordre

| Script | Rôle |
|---|---|
| `filtres_adrien.py` | Filtres particulaires. `auxiliary_pf` (alias `guided_pf`) est un **filtre guidé** : proposition décalée vers y_t (linéarisation de Pitt et Shephard), sans la première étape d'un filtre auxiliaire complet. Le papier utilise le filtre auxiliaire ; le PMH reste exact avec tout estimateur sans biais de la vraisemblance. |
| `pmh.py` | L'algorithme PMH : marche aléatoire gaussienne sur (β, φ, σ_η), vraisemblance estimée par le filtre. |
| `essai_nombre_particules.py` | Choix de N : 10 valeurs de θ tirées d'un run pilote, 100 répétitions du filtre par N ; plus petit N tel que Var(log L̂) ≤ 0,30 pour les 10 valeurs → **N = 256**. |
| `calibrer_pas_pmh.py` | Choix du pas : multiplicateurs 1 à 4 des pas de base (0,03 ; 0,01 ; 0,02), 3 graines chacun, critère MSJD → **facteur 3**, pas (0,09 ; 0,03 ; 0,06), environ 22 % d'acceptation (le papier vise 20 à 40 %). |
| `verifier_monte_carlo.py` | 10 chaînes de 5 000 itérations (1 000 de chauffe), départs dispersés ; R̂ scindé normalisé par rangs, ESS central et de queue (Vehtari et al., 2021), variabilité Monte Carlo. |
| `ess_analysis.py` | Même analyse avec un R̂ et un ESS « classiques » par chaîne (fichiers `*_ess_classique.csv`). |
| `validation_complementaire.py` | Vérifications supplémentaires (voir plus bas). À lancer après `verifier_monte_carlo.py`. |

```bash
pip install numpy pandas scipy matplotlib numba
cd rendu_PMH/code
python essai_nombre_particules.py      # choix de N
python calibrer_pas_pmh.py             # choix du pas
python verifier_monte_carlo.py         # 10 chaînes finales (environ 3 min sur 2 cœurs)
python validation_complementaire.py    # vérifications (environ 2 min sur 2 cœurs)
```

## Résultats (10 chaînes × 4 000 tirages après chauffe)

| | moyenne | IC à 95 % | R̂ | ESS |
|---|---|---|---|---|
| β | 0,935 | [0,752 ; 1,128] | 1,009 | 1 249 |
| φ | 0,941 | [0,880 ; 0,981] | 1,013 | 1 346 |
| σ_η | 0,192 | [0,143 ; 0,261] | 1,006 | 2 460 |

L'écart-type des moyennes entre chaînes (0,010 ; 0,003 ; 0,002) est environ dix fois plus petit que l'écart-type a posteriori (0,092 ; 0,027 ; 0,030) : la variabilité Monte Carlo est négligeable. Le R̂ de φ (1,013) est juste au-dessus du seuil strict de 1,01.

## Vérifications complémentaires (`validation_complementaire.py`)

- **Reproductibilité** : en relançant `verifier_monte_carlo.py`, on retrouve exactement les mêmes chiffres (graines fixées).
- **Traces et autocorrélations** (`graphique/Validation_traces_autocorrelations.png`) : les 10 chaînes se superposent ; l'autocorrélation tombe sous 0,1 après environ 35 itérations pour β et φ, 20 pour σ_η.
- **Prior contre posterior** (`graphique/Validation_prior_posterior.png`) : la posterior de φ est bien plus concentrée que la prior ; pour σ_η, elle est plus étroite et décalée vers les petites valeurs, mais la prior du papier reste assez informative.
- **N = 256 au point a posteriori** : Var(log L̂) = 0,24 (200 répétitions), sous le seuil de 0,30.
- **ESS** : 31 à 62 tirages indépendants pour 1 000 tirages, soit 3,8 à 7,5 ESS par seconde (329 s de calcul au total sur 2 cœurs ; dépend de la machine). Le tableau 8 du papier donne pour le PMH 3 374 (β), 1 546 (φ) et 2 439 (σ_η), sans préciser le nombre de tirages ni le temps de calcul.
- **Volatilité estimée** (`graphique/Validation_volatilite.png`) : β·exp(h_t/2) au cours du temps, avec un intervalle à 90 % ; pic fin 1998 (crise asiatique et russe), niveaux élevés en 2000–2001.
- **Données simulées** (`graphique/Validation_donnees_simulees.png`) : 3 séries de 522 points simulées avec θ = (0,935 ; 0,941 ; 0,192), 4 chaînes de 3 000 itérations chacune. Les 9 vraies valeurs sont toutes dans l'intervalle à 95 % : le code retrouve des paramètres connus.

Tableaux correspondants dans `code/validation/`.
