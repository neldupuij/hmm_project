import numpy as np

def metrique_et_derivees_sv(phi, sigma, beta, T):
    """
    Expression du tenseur métrique G(phi, sigma, beta) (éq. 58) et de ses dérivées partielles (éq. 59-61).
    Ordre des paramètres : q = [beta, sigma, phi].
    """
    a = 1/(1 - phi**2)

    g_11 = 2 * T / (beta**2)
    g_22 = 2 * T / (sigma**2)
    g_33 = 2 * phi**2 * (a**2) + (T - 1) * a
    g_23 = 2 * phi / (sigma**3) * a

    G = np.array([
        [g_11, 0, 0],
        [0, g_22, g_23],
        [0, g_23, g_33],
    ], dtype=float)

    dg_db_11 = -4 * T / (beta**3)

    dG_db = np.array([
            [dg_db_11, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ], dtype=float)

    dg_ds_22 = - 4 * T / (sigma**3)
    dg_ds_23 = - 6 * phi / (sigma**4) * a
    dG_ds = np.array([
        [0, 0, 0],
        [0, dg_ds_22, dg_ds_23],
        [0, dg_ds_23, 0],
    ], dtype=float)

    dg_dp_33 = (
        (2 * phi * (1 + T)) * (a**2)
        + (6 * phi**3) * (a**3)
    )
    dg_dp_23 = (
        2 / (sigma**3) * a
        + (4 * phi**2) / (sigma**3) * (a**2)
    )
    dG_dp = np.array([
        [0, 0, 0],
        [0, 0, dg_dp_23],
        [0, dg_dp_23, dg_dp_33],
    ], dtype=float)

    return G, [dG_db, dG_ds, dG_dp]

def dans_domaine_valide(q):
    """Vérifie la positivité (beta > 0, sigma > 0) et la stationnarité (-1 < phi < 1)."""
    beta, sigma, phi = q
    return (beta > 1e-8) and (sigma > 1e-8) and (-0.999999 < phi < 0.999999)