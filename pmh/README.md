# PMH sur l’AUD/USD

Le dossier contient notre reproduction de la partie PMH de la figure 7 de Shapovalova. On utilise les 522 log-rendements hebdomadaires AUD/USD reconstruits à partir de FRED DEXUSAL. On garde la dernière cotation de chaque semaine se terminant le mardi, puis on centre et réduit les log-rendements. L’article indique 519 rendements.

Le filtre guidé reprend le notebook d’Adrien. On a ajouté le suivi des ancêtres pour tirer une trajectoire de volatilité, et compilé la boucle du filtre avec Numba. Dans `pmh.py`, les commentaires numérotés suivent l’algorithme 2. Un rejet conserve ensemble le triplet, le chemin latent et la même estimation de vraisemblance.

## Lancer le code

Depuis le dossier `pmh`, avec Python et les dépendances installées.

```sh
python -m pip install -r requirements.txt
python pmh.py
python tracer_choix_particules.py
python tracer_figure7.py
```

`pmh.py` lance un test sur données simulées. Les scripts de tracé lisent les résultats sauvegardés et recréent les deux figures sans relancer les chaînes.

- `essai_nombre_particules.py` mesure la variance de la log-vraisemblance estimée sur dix triplets du pilote, avec 100 répétitions par couple (triplet, N). Les mesures présentes sont relues à la relance.
- `essai_taille_des_pas.py` compare les pas de base et les pas doublés à N fixé. `calibrer_pmh.py` contient aussi l’essai sur une grille de quatre multiplicateurs.
- `verifier_monte_carlo.py` refait le contrôle du filtre et les dix chaînes finales. L’archive complète des trajectoires est produite localement par ce script. L’archive incluse dans `mesures/` contient les chaînes de paramètres nécessaires à la figure.

## Réglages et résultats

On retient **256 particules**. C’est le premier choix de la grille qui passe sous notre seuil de variance de 0,30 aux dix triplets. La variance maximale passe de 0,451 à N = 128 à 0,242 à N = 256.

À N = 256, les pas **(0,06 / 0,02 / 0,04)** donnent une MSJD de 1,300, contre 0,622 avec les pas de base. L’acceptation passe de 53,9 % à 35,4 %. Les deux essais utilisent le même triplet initial et des graines différentes.

Les dix chaînes finales ont chacune 5 000 itérations, dont 1 000 de chauffe. Les moyennes a posteriori sont 0,944 pour β, 0,941 pour φ et 0,192 pour σ. La reproduction de la figure 7 reste partielle, en particulier pour σ. Le prior de l’expérience est celui de l’équation 75. Les sorties et diagnostics sont dans `mesures/`.

Sources : [Shapovalova (2021), algorithme 2 et figure 7](https://www.mdpi.com/1099-4300/23/4/466), [cours de Nicolas Chopin](https://nchopin.github.io/files/slides_pf.pdf#page=325), [FRED DEXUSAL](https://fred.stlouisfed.org/series/DEXUSAL) et [Vehtari et al. pour les diagnostics MCMC](https://arxiv.org/abs/1903.08008).
