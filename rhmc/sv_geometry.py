"""
Géométrie du modèle SV : espace libre, métrique G(q) et ses dérivées.
Espace libre : u = (log beta, atanh phi, log sigma).
Format bande de la métrique :
    G  = (d, e, G_u) : d (T,) diagonale du bloc latent, e (T-1,) sur-diagonale,
                       G_u (3x3) bloc paramètres.
    dG = [(dd, de, dG_u), ...] : dérivées par rapport à u_beta, u_phi, u_sigma.

Écarts par rapport à l'article (à documenter dans le mémoire) :
  - g23 = 2 phi a / sigma, et non sigma^3 (dérivation à partir de (54)-(55)) ;
  - coefficient 8, et non 6, dans dg22/dphi ;
  - +1/2 sur la diagonale du bloc latent : hessienne d'observation espérée.
"""
import numpy as np

# Bornes de validité des paramètres dans l'espace libre
U_MAX = np.array([30.0, 6.0, 30.0])


def vers_espace_libre(beta, phi, sigma):
    """ Applique des fonctions aux paramètres (beta, phi, sigma) pour la stabilité de l'algo
      (beta, phi, sigma) -> u = (log beta, atanh phi, log sigma)."""
    if beta <= 0.0 or sigma <= 0.0 or abs(phi) >= 1.0:
        raise ValueError("Paramètres hors domaine : beta > 0, |phi| < 1, sigma > 0.")
    return np.array([np.log(beta), np.arctanh(phi), np.log(sigma)])


def depuis_espace_libre(u):
    """
    u -> (beta, phi, sigma, jac), avec jac = (dbeta/du, dphi/du, dsigma/du).
    dphi/du = 1 - phi^2 = sech^2(u_phi), calculé directement pour éviter
    la perte de précision de 1 - phi^2.
    """
    beta = np.exp(u[0])
    phi = np.tanh(u[1])
    sigma = np.exp(u[2])
    jac = np.array([beta, 1.0 / np.cosh(u[1]) ** 2, sigma])
    return beta, phi, sigma, jac


def log_jacobien_et_grad(u):
    """log|det J| = u_beta + u_sigma + log(1 - phi^2), et son gradient en u."""
    a = abs(u[1])
    log_cosh = a + np.log1p(np.exp(-2.0 * a)) - np.log(2.0)  # log cosh stable
    log_jac = u[0] + u[2] - 2.0 * log_cosh                    # log(1-phi^2) = -2 log cosh
    grad = np.array([1.0, -2.0 * np.tanh(u[1]), 1.0])
    return float(log_jac), grad


def dans_domaine_valide(q):
    """Tous les éléments de q sont finis, et les paramètres (3 derniers) sont dans les bornes."""
    q = np.asarray(q, dtype=float)
    return bool(np.all(np.isfinite(q)) and np.all(np.abs(q[-3:]) < U_MAX))


# ----------------------------------------------------------------------
# Bloc paramètres (theta = beta, phi, sigma), éq. (56)-(61)
# ----------------------------------------------------------------------
def _g_theta(beta, phi, sigma, T):
    """Bloc 3x3 G_theta(beta, phi, sigma), éq. (56)-(58) avec la correction g23."""
    a = 1.0 / (1.0 - phi ** 2)
    g22 = 2.0 * phi ** 2 * a ** 2 + (T - 1.0) * a
    g23 = 2.0 * phi * a / sigma
    g33 = 2.0 * T / sigma ** 2
    return np.array([
        [2.0 * T / beta ** 2, 0.0, 0.0],
        [0.0, g22, g23],
        [0.0, g23, g33],
    ])


def _dg_theta(beta, phi, sigma, T):
    """Dérivées de G_theta par rapport à (beta, phi, sigma), éq. (59)-(61) corrigées."""
    a = 1.0 / (1.0 - phi ** 2)

    dG_b = np.zeros((3, 3))
    dG_b[0, 0] = -4.0 * T / beta ** 3

    dG_p = np.zeros((3, 3))
    dG_p[1, 1] = 2.0 * phi * (T + 1.0) * a ** 2 + 8.0 * phi ** 3 * a ** 3
    dG_p[1, 2] = dG_p[2, 1] = 2.0 * a / sigma + 4.0 * phi ** 2 * a ** 2 / sigma

    dG_s = np.zeros((3, 3))
    dG_s[1, 2] = dG_s[2, 1] = -2.0 * phi * a / sigma ** 2
    dG_s[2, 2] = -4.0 * T / sigma ** 3

    return [dG_b, dG_p, dG_s]


# ----------------------------------------------------------------------
# Bloc latent h (tridiagonal), éq. (50) et hessienne d'observation
# ----------------------------------------------------------------------

def _bloc_latent(phi, sigma, T):
    """Diagonale d et sur-diagonale e de G_h. Le +1/2 vient de la hessienne d'observation."""
    s2 = 1.0 / sigma ** 2
    d = np.full(T, (1.0 + phi ** 2) * s2 + 0.5)
    d[[0, -1]] = s2 + 0.5
    e = np.full(T - 1, -phi * s2)
    return d, e


def _derivees_latent(phi, sigma, T):
    """Dérivées (dd, de) par rapport à phi, puis par rapport à sigma."""
    s2 = 1.0 / sigma ** 2
    s3 = s2 / sigma

    dd_p = np.full(T, 2.0 * phi * s2)
    dd_p[[0, -1]] = 0.0
    de_p = np.full(T - 1, -s2)

    dd_s = np.full(T, -2.0 * (1.0 + phi ** 2) * s3)
    dd_s[[0, -1]] = -2.0 * s3
    de_s = np.full(T - 1, 2.0 * phi * s3)

    return (dd_p, de_p), (dd_s, de_s)


# ----------------------------------------------------------------------
# Métrique complète
# ----------------------------------------------------------------------

def metrique_sv(q, T):
    """
    G(q) = (d, e, G_u), sans dérivées.
    Renvoie None hors domaine. Une G non définie positive lève LinAlgError
    lors de la factorisation (voir integrator.factoriser).
    """
    if not dans_domaine_valide(q):
        return None
    beta, phi, sigma, jac = depuis_espace_libre(np.asarray(q[T:], dtype=float))
    d, e = _bloc_latent(phi, sigma, T)
    G_u = _g_theta(beta, phi, sigma, T) * np.outer(jac, jac)
    return d, e, G_u


def metrique_et_derivees_sv(q, T):
    """
    (G, dG) avec dG[k] = dG/du_k. Renvoie (None, None) hors domaine.
    Règle du produit sur G_u = J G_theta J, avec J = diag(jac).
    """
    if not dans_domaine_valide(q):
        return None, None
    beta, phi, sigma, jac = depuis_espace_libre(np.asarray(q[T:], dtype=float))

    G_th = _g_theta(beta, phi, sigma, T)
    dG_th = _dg_theta(beta, phi, sigma, T)
    d, e = _bloc_latent(phi, sigma, T)
    (dd_p, de_p), (dd_s, de_s) = _derivees_latent(phi, sigma, T)

    # d(jac_k)/du_k : beta, -2 phi (1-phi^2), sigma
    dj = np.array([jac[0], -2.0 * phi * jac[1], jac[2]])
    G_u = G_th * np.outer(jac, jac)

    dG_u = []
    for k in range(3):
        ek = np.zeros(3)
        ek[k] = dj[k]
        dG_u.append(G_th * (np.outer(ek, jac) + np.outer(jac, ek))
                    + dG_th[k] * jac[k] * np.outer(jac, jac))

    dG = [
        (np.zeros(T), np.zeros(T - 1), dG_u[0]),
        (dd_p * jac[1], de_p * jac[1], dG_u[1]),
        (dd_s * jac[2], de_s * jac[2], dG_u[2]),
    ]
    return (d, e, G_u), dG