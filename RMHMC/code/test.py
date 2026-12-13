"""
Tests de validation du modèle RMHMC SV, dans l'ordre des dépendances :
  1. termes de sv_model et Jacobien, par différences finies
  2. cible jointe log_cible_et_grad
  3. métrique G et dG
  4. gradient de H (gradient_base + grad_q) contre différences finies de H
  5. |dH| en fonction de eps (diagnostic)
  6. réversibilité de pas_leapfrog

Lancer : python test_rmhmc.py
"""
import numpy as np

import RMHMC.code.integrator as integrator
import RMHMC.code.rmhmc as rmhmc
import RMHMC.code.sv_geometry as sv_geometry
import RMHMC.code.sv_model as sv_model


# ----------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------
def gradient_numerique(f, x, h=1e-6):
    """Gradient de f : R^n -> R par différences centrales."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = h
        g[i] = (f(x + dx) - f(x - dx)) / (2.0 * h)
    return g


def erreur_relative(num, ana):
    """max |num - ana| / max(1, max |ana|)."""
    return float(np.max(np.abs(num - ana)) / max(1.0, float(np.max(np.abs(ana)))))


def etat_aleatoire(T, rng):
    """q = [h, log beta, atanh phi, log sigma] dans une zone raisonnable."""
    h = rng.normal(0.0, 0.3, T)
    u = np.array([np.log(0.95), np.arctanh(0.9), np.log(rng.uniform(0.15, 0.3))])
    return np.concatenate([h, u + rng.normal(0.0, 0.05, 3)])


def etat_valide(T, y, rng, essais=200):
    """Tire des états jusqu'à en trouver un où la géométrie est exploitable."""
    for _ in range(essais):
        q = etat_aleatoire(T, rng)
        e = integrator.etat_geometrique(q, y)
        if e is not None:
            return q, e
    raise RuntimeError("Aucun état valide trouvé.")


def aplatir(G):
    """Triplet bande (d, e, G_u) -> matrice dense (T+3, T+3). Tests uniquement."""
    d, e, G_u = G
    T = len(d)
    M = np.zeros((T + 3, T + 3))
    idx = np.arange(T)
    M[idx, idx] = d
    M[idx[:-1], idx[:-1] + 1] = e
    M[idx[:-1] + 1, idx[:-1]] = e
    M[T:, T:] = G_u
    return M


def H_de(q, p, y):
    e = integrator.etat_geometrique(q, y)
    if e is None:
        return np.inf
    return integrator.energie_hamiltonienne(e.log_c, e.F, p)


# ----------------------------------------------------------------------
# 1. Termes du modèle et Jacobien
# ----------------------------------------------------------------------
def test_termes_modele(T=20, seed=0, seuil=1e-6):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(T) * 0.5
    h = rng.normal(0.0, 0.3, T)
    beta, phi, sigma = 0.9, 0.9, 0.25
    ok = True

    # Observation : grad en h, puis en beta (scalaire, encapsulé en tableau)
    _, g_h, g_b = sv_model.log_observation_et_grad(h, beta, y)
    e_h = erreur_relative(
        gradient_numerique(lambda x: sv_model.log_observation_et_grad(x, beta, y)[0], h), g_h)
    e_b = erreur_relative(
        gradient_numerique(lambda b: sv_model.log_observation_et_grad(h, b[0], y)[0], np.array([beta])),
        np.array([g_b]))
    print(f"  observation : err h={e_h:.2e}, err beta={e_b:.2e}")
    ok &= max(e_h, e_b) < seuil

    # Latent : grad en h, phi, sigma
    _, g_h, g_phi, g_sig = sv_model.log_latent_et_grad(h, phi, sigma)
    e_h = erreur_relative(
        gradient_numerique(lambda x: sv_model.log_latent_et_grad(x, phi, sigma)[0], h), g_h)
    e_phi = erreur_relative(
        gradient_numerique(lambda t: sv_model.log_latent_et_grad(h, t[0], sigma)[0], np.array([phi])),
        np.array([g_phi]))
    e_sig = erreur_relative(
        gradient_numerique(lambda t: sv_model.log_latent_et_grad(h, phi, t[0])[0], np.array([sigma])),
        np.array([g_sig]))
    print(f"  latent      : err h={e_h:.2e}, err phi={e_phi:.2e}, err sigma={e_sig:.2e}")
    ok &= max(e_h, e_phi, e_sig) < seuil

    # Prior : grad en (beta, phi, sigma)
    theta = np.array([beta, phi, sigma])
    _, g_th = sv_model.log_prior_et_grad(beta, phi, sigma)
    e_th = erreur_relative(
        gradient_numerique(lambda t: sv_model.log_prior_et_grad(t[0], t[1], t[2])[0], theta), g_th)
    print(f"  prior       : err theta={e_th:.2e}")
    ok &= e_th < seuil

    # Jacobien : grad en u
    u = np.array([np.log(beta), np.arctanh(phi), np.log(sigma)])
    _, g_jac = sv_geometry.log_jacobien_et_grad(u)
    e_jac = erreur_relative(
        gradient_numerique(lambda v: sv_geometry.log_jacobien_et_grad(v)[0], u), g_jac)
    print(f"  jacobien    : err u={e_jac:.2e}")
    ok &= e_jac < seuil

    print(f"Test termes modèle : {'OK' if ok else 'ÉCHEC'}")
    return bool(ok)


# ----------------------------------------------------------------------
# 2. Cible jointe
# ----------------------------------------------------------------------
def test_cible_jointe(T=20, seed=0, seuil=1e-6):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(T) * 0.5
    q, _ = etat_valide(T, y, rng)

    _, grad = sv_model.log_cible_et_grad(q, y)
    num = gradient_numerique(lambda x: sv_model.log_cible_et_grad(x, y)[0], q)
    err_h = erreur_relative(num[:T], grad[:T])
    err_u = erreur_relative(num[T:], grad[T:])
    print(f"  err h={err_h:.2e}, err u={err_u:.2e}")
    ok = max(err_h, err_u) < seuil
    print(f"Test cible jointe : {'OK' if ok else 'ÉCHEC'}")
    return bool(ok)


# ----------------------------------------------------------------------
# 3. Métrique
# ----------------------------------------------------------------------
def test_metrique(T=20, seed=0, eps=1e-5, seuil=1e-6):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(T) * 0.5
    q, _ = etat_valide(T, y, rng)

    G, dG = sv_geometry.metrique_et_derivees_sv(q, T)
    echelle = float(np.max(np.abs(aplatir(G))))

    ok = True
    for k in range(3):
        dq = np.zeros_like(q)
        dq[T + k] = eps
        Gp, _ = sv_geometry.metrique_et_derivees_sv(q + dq, T)
        Gm, _ = sv_geometry.metrique_et_derivees_sv(q - dq, T)
        if Gp is None or Gm is None:
            print(f"  k={k} : perturbation hors domaine")
            ok = False
            continue
        num = (aplatir(Gp) - aplatir(Gm)) / (2.0 * eps)
        err = float(np.max(np.abs(num - aplatir(dG[k])))) / echelle
        print(f"  k={k} : erreur relative (échelle de G) = {err:.2e}")
        ok &= err < seuil

    print(f"Test métrique : {'OK' if ok else 'ÉCHEC'}")
    return bool(ok)


# ----------------------------------------------------------------------
# 4. Gradient de H
# ----------------------------------------------------------------------
def test_gradient_H(T=20, seed=0, eps=1e-6, seuil=1e-4):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(T) * 0.5
    q, e = etat_valide(T, y, rng)
    p = rng.standard_normal(T + 3)

    grad_ana = integrator._grad_q(e.F, p, e.base, e.dG)
    num = gradient_numerique(lambda x: H_de(x, p, y), q, h=eps)
    if not np.all(np.isfinite(num)):
        print("  gradient numérique non fini : H non fini au voisinage de q")
        print("Test gradient H : ÉCHEC")
        return False

    ecart = np.abs(grad_ana - num)
    rel_h = float(np.max(ecart[:T]) / (np.max(np.abs(num[:T])) + 1e-8))
    rel_p = float(np.max(ecart[T:]) / (np.max(np.abs(num[T:])) + 1e-8))
    print(f"  bloc h      : erreur rel={rel_h:.2e}")
    print(f"  bloc params : erreur rel={rel_p:.2e}")
    ok = max(rel_h, rel_p) < seuil
    print(f"Test gradient H : {'OK' if ok else 'ÉCHEC'}")
    return bool(ok)


# ----------------------------------------------------------------------
# 5. |dH| en fonction de eps (diagnostic)
# ----------------------------------------------------------------------
def test_echelle_eps(T=20, seed=0, epsilons=(0.04, 0.02, 0.01, 0.005)):
    """
    Après un pas, |dH| doit décroître avec eps (ordre local ~ eps^2 à eps^3).
    Pente log-log médiane > 1.5 attendue. Sinon : erreur de gradient ou de métrique.
    """
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(T) * 0.5
    _, e0 = etat_valide(T, y, rng)
    p0 = rmhmc.echantillonner_impulsion(e0.F, rng)
    H0 = integrator.energie_hamiltonienne(e0.log_c, e0.F, p0)

    mesures = []
    for eps in epsilons:
        integrator.DIAG.clear()
        r = integrator.pas_leapfrog(e0, p0, eps, y)
        if r is None:
            print(f"  eps={eps:.1e} : pas rejeté, DIAG={dict(integrator.DIAG)}")
            continue
        e1, p1 = r
        dH = abs(integrator.energie_hamiltonienne(e1.log_c, e1.F, p1) - H0)
        mesures.append((eps, dH))
        print(f"  eps={eps:.1e} : |dH| = {dH:.3e}")

    if len(mesures) < 2:
        print("Test échelle eps : ÉCHEC (moins de deux pas acceptés)")
        return False

    pentes = [np.log(da / db) / np.log(ea / eb)
              for (ea, da), (eb, db) in zip(mesures[:-1], mesures[1:]) if da > 0 and db > 0]
    print(f"  pentes log-log successives : {np.round(pentes, 2)}")
    ok = len(pentes) > 0 and float(np.median(pentes)) > 1.5
    print(f"Test échelle eps (diagnostic) : {'OK' if ok else 'SUSPECT'}")
    return bool(ok)


# ----------------------------------------------------------------------
# 6. Réversibilité
# ----------------------------------------------------------------------
def test_reversibilite(T=519, seed=0, eps=0.01, n_fp=12, tol=1e-7, seuil=1e-7):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(T) * 0.5
    _, e0 = etat_valide(T, y, rng)
    p0 = rmhmc.echantillonner_impulsion(e0.F, rng)

    r1 = integrator.pas_leapfrog(e0, p0, eps, y, n_fp=n_fp, tol=tol)
    if r1 is None:
        print("  premier pas rejeté")
        print("Test réversibilité : ÉCHEC")
        return False
    e1, p1 = r1

    r2 = integrator.pas_leapfrog(e1, -p1, eps, y, n_fp=n_fp, tol=tol)
    if r2 is None:
        print("  pas retour rejeté")
        print("Test réversibilité : ÉCHEC")
        return False
    e2, p2 = r2

    err = max(float(np.max(np.abs(e2.q - e0.q))), float(np.max(np.abs(-p2 - p0))))
    print(f"  erreur max (q, p) = {err:.2e}")
    ok = err < seuil
    print(f"Test réversibilité : {'OK' if ok else 'ÉCHEC'}")
    return bool(ok)


if __name__ == "__main__":
    resultats = {}
    print("[1] Termes du modèle et Jacobien")
    resultats["termes"] = test_termes_modele()
    print("[2] Cible jointe")
    resultats["cible"] = test_cible_jointe()
    print("[3] Métrique")
    resultats["metrique"] = test_metrique()
    print("[4] Gradient de H")
    resultats["gradient_H"] = test_gradient_H()
    print("[5] Échelle en eps (diagnostic)")
    resultats["echelle_eps"] = test_echelle_eps()
    print("[6] Réversibilité")
    resultats["reversibilite"] = test_reversibilite()
    print("-" * 40)
    for nom, ok in resultats.items():
        print(f"{nom:15s} : {'OK' if ok else 'ÉCHEC'}")