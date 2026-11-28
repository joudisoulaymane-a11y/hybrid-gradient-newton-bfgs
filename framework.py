"""
hybrid_framework.py
====================
Framework unifié pour méthodes hybrides d'optimisation.
Fichier autonome et complet — aucune dépendance externe au projet.

Contient :
  - Fonctions test        : Rosenbrock, Dixon-Price, Quadratiques SPD
                            35 problèmes, dimensions n = 2 … 1000
  - Utilitaires math      : Wolfe fortes, Cholesky, Newton régularisé, BFGS
  - 4 baselines           : Gradient, BFGS (scipy), Newton, L-BFGS (scipy)
  - 3 hybrides            : S1 (distance), S2 (coût-bénéfice), S3 (apprentissage)
  - Interface unifiée     : chaque méthode retourne le même dict standardisé
  - Visualisation         : courbes de convergence, timeline, animation GIF,
                            profils Dolan-Moré, dashboard de synthèse
  - Comparaison auto      : run_benchmark, print_summary, analyse_comparative,
                            export_csv, run_full_comparison

Usage rapide :
    python hybrid_framework.py --quick --no-anim   # benchmark rapide, sans GIF
    python hybrid_framework.py                     # benchmark complet + GIF
    python hybrid_framework.py --test              # test unitaire (1 problème)
"""

import numpy as np
import time
import warnings
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve, LinAlgError

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTES GLOBALES
# ══════════════════════════════════════════════════════════════════════════════

TOL      = 1e-6      # critère d'arrêt sur ‖∇f‖
MAX_ITER = 2000      # budget maximal d'itérations
METHODS  = ["GRAD", "BFGS", "NEWTON", "LBFGS", "HYB-S1", "HYB-S2", "HYB-S3"]

# ══════════════════════════════════════════════════════════════════════════════
# 1. FONCTIONS TEST
# ══════════════════════════════════════════════════════════════════════════════

# ── Rosenbrock généralisée ────────────────────────────────────────────────────

def rosenbrock(x):
    return sum(100*(x[i+1]-x[i]**2)**2 + (1-x[i])**2
               for i in range(len(x)-1))

def rosenbrock_grad(x):
    n = len(x)
    g = np.zeros(n)
    for i in range(n-1):
        g[i]   += -400*x[i]*(x[i+1]-x[i]**2) - 2*(1-x[i])
        g[i+1] +=  200*(x[i+1]-x[i]**2)
    return g

def rosenbrock_hess(x):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n-1):
        H[i, i]     += -400*(x[i+1] - 3*x[i]**2) + 2
        H[i, i+1]    = H[i+1, i] = -400*x[i]
        H[i+1, i+1] +=  200
    return H

# ── Dixon-Price ───────────────────────────────────────────────────────────────

def dixon_price(x):
    n = len(x)
    f = (x[0]-1)**2
    for i in range(1, n):
        f += (i+1)*(2*x[i]**2 - x[i-1])**2
    return f

def dixon_price_grad(x):
    n = len(x)
    g = np.zeros(n)
    g[0] = 2*(x[0]-1)
    for i in range(1, n):
        g[i]   += 4*(i+1)*x[i]*(2*x[i]**2 - x[i-1])
        g[i-1] -= 2*(i+1)*(2*x[i]**2 - x[i-1])
    return g

def dixon_price_hess(x):
    n = len(x)
    H = np.zeros((n, n))
    H[0, 0] = 2
    for i in range(1, n):
        c = i+1
        H[i, i]     = 4*c*(6*x[i]**2 - x[i-1])
        H[i, i-1]   = H[i-1, i] = -4*c*x[i]
        H[i-1, i-1] += 2*c
    return H

# ── Quadratique SPD (Hessien défini positif) ─────────────────────────────────

def make_quadratic(n, cond=10.0, seed=0):
    """Crée une fonction quadratique f(x) = 0.5 xᵀQx + bᵀx avec cond(Q)=cond."""
    rng  = np.random.RandomState(seed)
    eigs = np.logspace(0, np.log10(cond), n)
    V, _ = np.linalg.qr(rng.randn(n, n))
    Q    = V @ np.diag(eigs) @ V.T
    b    = rng.randn(n)
    x_opt = -np.linalg.solve(Q, b)
    f_opt  = 0.5*x_opt@Q@x_opt + b@x_opt
    return Q, b, x_opt, f_opt

def quadratic(x, Q, b):     return 0.5*x@Q@x + b@x
def quadratic_grad(x, Q, b): return Q@x + b
def quadratic_hess(x, Q, b): return Q.copy()

# ── Catalogue de problèmes ────────────────────────────────────────────────────

def build_problems():
    """
    Retourne une liste de 35 problèmes test couvrant n = 2 à 1000.
    Chaque dict contient : name, n, cat, f, grad, hess, x0, f_opt.

    Catégorie A (14 pb) — Quadratiques SPD, n = 10..200, cond = 10/100/1000
    Catégorie B (13 pb) — Non convexes : Rosenbrock (n=2..100),
                          Dixon-Price (n=5..200)
    Catégorie C (8  pb) — Grande dimension, n = 200..1000, cond = 1000/10000
    """
    problems = []

    # ── Catégorie A — Quadratiques (14 problèmes) ─────────────────────────────
    # n = 10, 20, 50, 100, 200  ×  cond = 10, 100  →  10 pb
    # n = 50, 100               ×  cond = 1000      →   4 pb  (→ 14 total)
    for n in [10, 20, 50, 100, 200]:
        for cond, seed in [(10, 0), (100, 1)]:
            Q, b, _, f_opt = make_quadratic(n, cond, seed)
            problems.append({
                "name":  f"Quad-n{n}-k{int(cond)}",
                "n":     n,
                "cat":   "A",
                "f":     lambda x, Q=Q, b=b: quadratic(x, Q, b),
                "grad":  lambda x, Q=Q, b=b: quadratic_grad(x, Q, b),
                "hess":  lambda x, Q=Q, b=b: quadratic_hess(x, Q, b),
                "x0":    np.ones(n),
                "f_opt": f_opt,
            })
    for n in [50, 100]:
        Q, b, _, f_opt = make_quadratic(n, cond=1000, seed=4)
        problems.append({
            "name":  f"Quad-n{n}-k1000",
            "n":     n,
            "cat":   "A",
            "f":     lambda x, Q=Q, b=b: quadratic(x, Q, b),
            "grad":  lambda x, Q=Q, b=b: quadratic_grad(x, Q, b),
            "hess":  lambda x, Q=Q, b=b: quadratic_hess(x, Q, b),
            "x0":    np.ones(n),
            "f_opt": f_opt,
        })

    # ── Catégorie B — Non convexes (13 problèmes) ─────────────────────────────
    # Rosenbrock : n = 2, 5, 10, 20, 50, 100  →  6 pb
    for n in [2, 5, 10, 20, 50, 100]:
        x0 = np.full(n, -1.2); x0[::2] = 1.0
        problems.append({
            "name":  f"Rosen-n{n}",
            "n":     n,
            "cat":   "B",
            "f":     rosenbrock,
            "grad":  rosenbrock_grad,
            "hess":  rosenbrock_hess,
            "x0":    x0,
            "f_opt": 0.0,
        })
    # Dixon-Price : n = 5, 10, 20, 50, 100, 200, 500  →  7 pb
    for n in [5, 10, 20, 50, 100, 200, 500]:
        problems.append({
            "name":  f"Dixon-n{n}",
            "n":     n,
            "cat":   "B",
            "f":     dixon_price,
            "grad":  dixon_price_grad,
            "hess":  dixon_price_hess,
            "x0":    np.full(n, 2.0),
            "f_opt": 0.0,
        })

    # ── Catégorie C — Grande dimension (8 problèmes) ──────────────────────────
    # n = 200, 500, 1000  ×  cond = 1000/10000  →  6 pb
    # n = 200, 500        ×  cond = 100000       →  2 pb  (→ 8 total)
    for n in [200, 500, 1000]:
        for cond, seed in [(1000, 2), (10000, 3)]:
            Q, b, _, f_opt = make_quadratic(n, cond, seed)
            problems.append({
                "name":  f"LargeQuad-n{n}-k{int(cond)}",
                "n":     n,
                "cat":   "C",
                "f":     lambda x, Q=Q, b=b: quadratic(x, Q, b),
                "grad":  lambda x, Q=Q, b=b: quadratic_grad(x, Q, b),
                "hess":  lambda x, Q=Q, b=b: quadratic_hess(x, Q, b),
                "x0":    np.ones(n),
                "f_opt": f_opt,
            })
    for n in [200, 500]:
        Q, b, _, f_opt = make_quadratic(n, cond=100000, seed=5)
        problems.append({
            "name":  f"LargeQuad-n{n}-k100000",
            "n":     n,
            "cat":   "C",
            "f":     lambda x, Q=Q, b=b: quadratic(x, Q, b),
            "grad":  lambda x, Q=Q, b=b: quadratic_grad(x, Q, b),
            "hess":  lambda x, Q=Q, b=b: quadratic_hess(x, Q, b),
            "x0":    np.ones(n),
            "f_opt": f_opt,
        })

    return problems


# ══════════════════════════════════════════════════════════════════════════════
# 2. UTILITAIRES MATHÉMATIQUES
# ══════════════════════════════════════════════════════════════════════════════

def wolfe_line_search(f, grad, x, p, g, f0, c1=1e-4, c2=0.9, max_ls=40):
    """
    Recherche linéaire satisfaisant les conditions de Wolfe fortes.
    Retourne alpha tel que :
      f(x+alpha*p) <= f0 + c1*alpha*(g@p)   [Armijo]
      |grad(x+alpha*p)@p| <= c2*|g@p|        [courbure forte]
    """
    alpha, alpha_lo, alpha_hi = 1.0, 0.0, np.inf
    derphi0 = g @ p
    if derphi0 >= 0:
        return 1e-8   # direction non descendante

    for _ in range(max_ls):
        x_new  = x + alpha * p
        f_new  = f(x_new)
        if f_new > f0 + c1*alpha*derphi0:
            alpha_hi = alpha
            alpha    = 0.5*(alpha_lo + alpha_hi)
        else:
            g_new   = grad(x_new)
            derphi  = g_new @ p
            if abs(derphi) <= -c2*derphi0:
                return alpha
            if derphi >= 0:
                alpha_hi = alpha
            alpha_lo = alpha
            alpha = 2*alpha if alpha_hi == np.inf else 0.5*(alpha_lo + alpha_hi)

    return max(alpha, 1e-10)


def is_pos_def(H):
    """Teste la définie positivité via factorisation de Cholesky."""
    try:
        cho_factor(H + 1e-10*np.eye(len(H)))
        return True
    except LinAlgError:
        return False


def newton_direction(H, g):
    """
    Direction de Newton avec régularisation progressive.
    Résout (H + beta*I)p = -g avec beta croissant jusqu'à obtenir
    une direction descendante (g@p < 0).
    """
    n = len(g)
    for beta in [0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0]:
        try:
            c, low = cho_factor(H + beta*np.eye(n))
            p = -cho_solve((c, low), g)
            if g @ p < 0:
                return p
        except LinAlgError:
            pass
    return -g   # repli sur gradient


def bfgs_update(H, s, y):
    """
    Mise à jour BFGS de l'approximation inverse du Hessien H ≈ [∇²f]⁻¹.
    Formule de Sherman-Morrison-Woodbury :
      H+ = (I - ρ·s·yᵀ) H (I - ρ·y·sᵀ) + ρ·s·sᵀ
    """
    sy = s @ y
    if sy < 1e-10:
        return H
    rho = 1.0 / sy
    I   = np.eye(len(s))
    A   = I - rho * np.outer(s, y)
    B   = I - rho * np.outer(y, s)
    return A @ H @ B + rho * np.outer(s, s)



# ══════════════════════════════════════════════════════════════════════════════
# 3. BASELINES
# ══════════════════════════════════════════════════════════════════════════════

def run_gradient(prob):
    """Gradient à pas variable (recherche linéaire de Wolfe)."""
    x = prob["x0"].copy()
    f, grad = prob["f"], prob["grad"]
    n_it = n_eval = 0
    history = {"f": [], "gnorm": [], "x": []}
    t0 = time.perf_counter()

    for _ in range(MAX_ITER):
        g  = grad(x); n_eval += 1
        gn = np.linalg.norm(g)
        history["f"].append(f(x))
        history["gnorm"].append(gn)
        history["x"].append(x.copy())
        if gn < TOL:
            break
        p     = -g
        alpha = wolfe_line_search(f, grad, x, p, g, f(x)); n_eval += 1
        x     = x + alpha * p
        n_it += 1

    return {
        "n_it":    n_it,
        "n_eval":  n_eval,
        "t_wall":  time.perf_counter() - t0,
        "f_val":   f(x),
        "f_err":   abs(f(x) - prob["f_opt"]),
        "success": np.linalg.norm(grad(x)) < TOL * 10,
        "history": history,
        "method":  "GRAD",
    }


def run_bfgs_scipy(prob):
    """BFGS via scipy.optimize.minimize — Baseline 2."""
    x0     = prob["x0"].copy()
    n_eval = [0]
    history = {"f": [], "gnorm": []}

    def f_count(x):
        n_eval[0] += 1
        return prob["f"](x)

    def callback(xk):
        history["f"].append(prob["f"](xk))
        history["gnorm"].append(np.linalg.norm(prob["grad"](xk)))

    t0  = time.perf_counter()
    res = minimize(f_count, x0,
                   jac=prob["grad"],
                   method="BFGS",
                   callback=callback,
                   options={"gtol": TOL, "maxiter": MAX_ITER})

    return {
        "n_it":    res.nit,
        "n_eval":  n_eval[0],
        "t_wall":  time.perf_counter() - t0,
        "f_val":   res.fun,
        "f_err":   abs(res.fun - prob["f_opt"]),
        "success": res.success,
        "history": history,
        "method":  "BFGS",
    }


def run_newton(prob):
    """Newton avec régularisation et recherche linéaire de Wolfe."""
    x = prob["x0"].copy()
    f, grad, hess = prob["f"], prob["grad"], prob["hess"]
    n_it = n_eval = 0
    history = {"f": [], "gnorm": [], "x": []}
    t0 = time.perf_counter()

    for _ in range(MAX_ITER):
        g  = grad(x); n_eval += 1
        gn = np.linalg.norm(g)
        history["f"].append(f(x))
        history["gnorm"].append(gn)
        history["x"].append(x.copy())
        if gn < TOL:
            break
        H     = hess(x)
        p     = newton_direction(H, g)
        alpha = wolfe_line_search(f, grad, x, p, g, f(x)); n_eval += 1
        x     = x + alpha * p
        n_it += 1

    return {
        "n_it":    n_it,
        "n_eval":  n_eval,
        "t_wall":  time.perf_counter() - t0,
        "f_val":   f(x),
        "f_err":   abs(f(x) - prob["f_opt"]),
        "success": np.linalg.norm(grad(x)) < TOL * 10,
        "history": history,
        "method":  "NEWTON",
    }


def run_lbfgs_scipy(prob):
    """L-BFGS via scipy.optimize.minimize — Baseline 4."""
    x0     = prob["x0"].copy()
    n_eval = [0]
    history = {"f": [], "gnorm": []}

    def f_count(x):
        n_eval[0] += 1
        return prob["f"](x)

    def callback(xk):
        history["f"].append(prob["f"](xk))
        history["gnorm"].append(np.linalg.norm(prob["grad"](xk)))

    t0  = time.perf_counter()
    res = minimize(f_count, x0,
                   jac=prob["grad"],
                   method="L-BFGS-B",
                   callback=callback,
                   options={"gtol": TOL, "maxiter": MAX_ITER})

    return {
        "n_it":    res.nit,
        "n_eval":  n_eval[0],
        "t_wall":  time.perf_counter() - t0,
        "f_val":   res.fun,
        "f_err":   abs(res.fun - prob["f_opt"]),
        "success": res.success,
        "history": history,
        "method":  "LBFGS",
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. HYBRIDE S1 — Distance à l'optimum
# ══════════════════════════════════════════════════════════════════════════════

def run_hyb_s1(prob, delta=1e-8):
    """
    Stratégie 1 : commutation par norme du gradient et positivité du Hessien.
      - ‖∇f‖ > eps_g  → Gradient  (exploration globale)
      - H défini positif → Newton   (exploitation locale rapide)
      - sinon          → BFGS      (repli quasi-Newton)
    eps_g est adaptatif : 1% de la norme initiale du gradient.
    """
    x = prob["x0"].copy()
    f, grad, hess = prob["f"], prob["grad"], prob["hess"]
    n = len(x)

    # Seuil adaptatif
    g0    = grad(x)
    eps_g = max(1e-3, 0.01 * np.linalg.norm(g0))

    H_bfgs = np.eye(n)
    n_it = n_eval = 0
    history = {"f": [], "gnorm": [], "method": [], "x": []}
    t0 = time.perf_counter()

    for _ in range(MAX_ITER):
        g  = grad(x); n_eval += 1
        gn = np.linalg.norm(g)
        history["f"].append(f(x))
        history["gnorm"].append(gn)
        history["x"].append(x.copy())
        if gn < TOL:
            break

        # ── Règle de commutation ──────────────────────────────────────────
        if gn > eps_g:
            method = "GRAD"
            p      = -g
        elif is_pos_def(hess(x) + delta * np.eye(n)):
            method = "NEWTON"
            p      = newton_direction(hess(x), g)
        else:
            method = "BFGS"
            p      = -H_bfgs @ g

        history["method"].append(method)

        # ── Pas + mise à jour BFGS ────────────────────────────────────────
        alpha  = wolfe_line_search(f, grad, x, p, g, f(x)); n_eval += 1
        s      = alpha * p
        x_new  = x + s
        y      = grad(x_new) - g; n_eval += 1
        if s @ y > 1e-10:
            H_bfgs = bfgs_update(H_bfgs, s, y)
        x    = x_new
        n_it += 1

    return {
        "n_it":    n_it,
        "n_eval":  n_eval,
        "t_wall":  time.perf_counter() - t0,
        "f_val":   f(x),
        "f_err":   abs(f(x) - prob["f_opt"]),
        "success": np.linalg.norm(grad(x)) < TOL * 10,
        "history": history,
        "method":  "HYB-S1",
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. HYBRIDE S2 — Coût-bénéfice
# ══════════════════════════════════════════════════════════════════════════════

def run_hyb_s2(prob, n_ref=50, delta=1e-8, beta=0.1):
    """
    Stratégie 2 : m* = argmax_m  Δf_pred(m) / C_dyn(m)
    Coûts statiques initiaux : C(GRAD)=1, C(BFGS)=2, C(NEWTON)=(n/n_ref)²
    Mis à jour dynamiquement par moyenne glissante sur les temps réels.
    """
    x = prob["x0"].copy()
    f, grad, hess = prob["f"], prob["grad"], prob["hess"]
    n = len(x)

    H_bfgs = np.eye(n)
    C_static = {
        "GRAD":   1.0,
        "BFGS":   2.0,
        "NEWTON": max(1.0, (n / n_ref)**2),
    }
    C_dyn = dict(C_static)   # copie pour mise à jour dynamique

    n_it = n_eval = 0
    history = {"f": [], "gnorm": [], "method": [], "C_dyn": [], "x": []}
    t0 = time.perf_counter()

    for _ in range(MAX_ITER):
        g  = grad(x); n_eval += 1
        gn = np.linalg.norm(g)
        history["f"].append(f(x))
        history["gnorm"].append(gn)
        history["x"].append(x.copy())
        if gn < TOL:
            break

        # ── Calcul des directions et réductions prédites ──────────────────
        p_grad = -g
        df_grad = gn**2                   # ‖g‖² = -gᵀp_grad

        p_bfgs  = -H_bfgs @ g
        df_bfgs = max(0.0, -g @ p_bfgs)  # modèle linéaire

        H = hess(x)
        if is_pos_def(H + delta*np.eye(n)):
            p_newt  = newton_direction(H, g)
            df_newt = max(0.0, -g @ p_newt - 0.5 * p_newt @ H @ p_newt)
        else:
            p_newt  = None
            df_newt = 0.0

        candidates = {
            "GRAD":   (p_grad,  df_grad),
            "BFGS":   (p_bfgs,  df_bfgs),
        }
        if p_newt is not None:
            candidates["NEWTON"] = (p_newt, df_newt)

        # ── Sélection par score coût-bénéfice ─────────────────────────────
        best_m, best_score = "GRAD", -1.0
        for m, (p, df) in candidates.items():
            score = df / C_dyn[m] if C_dyn[m] > 0 else 0.0
            if score > best_score:
                best_score, best_m = score, m

        p = candidates[best_m][0]
        history["method"].append(best_m)
        history["C_dyn"].append(dict(C_dyn))

        # ── Pas + mise à jour coûts dynamiques ────────────────────────────
        t_m    = time.perf_counter()
        alpha  = wolfe_line_search(f, grad, x, p, g, f(x)); n_eval += 1
        t_m    = time.perf_counter() - t_m
        C_dyn[best_m] = (1-beta)*C_dyn[best_m] + beta * max(t_m*1000, 0.01)

        s     = alpha * p
        x_new = x + s
        y     = grad(x_new) - g; n_eval += 1
        if s @ y > 1e-10:
            H_bfgs = bfgs_update(H_bfgs, s, y)
        x    = x_new
        n_it += 1

    return {
        "n_it":    n_it,
        "n_eval":  n_eval,
        "t_wall":  time.perf_counter() - t0,
        "f_val":   f(x),
        "f_err":   abs(f(x) - prob["f_opt"]),
        "success": np.linalg.norm(grad(x)) < TOL * 10,
        "history": history,
        "C_dyn":   C_dyn,
        "method":  "HYB-S2",
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. HYBRIDE S3 — Apprentissage en ligne
# ══════════════════════════════════════════════════════════════════════════════

class LogisticClassifier:
    """
    Régression logistique multinomiale légère (3 classes : GRAD/BFGS/NEWTON).
    Mise à jour en ligne par descente de gradient stochastique.
    """
    METHODS = ["GRAD", "BFGS", "NEWTON"]
    K = 3

    def __init__(self, d=5, lr=0.05):
        self.theta = np.zeros((self.K, d))
        self.lr    = lr
        self.d     = d

    def predict(self, phi):
        """Retourne les probabilités P(m | phi) via softmax."""
        logits  = self.theta @ phi
        logits -= logits.max()           # stabilisation numérique
        probs   = np.exp(logits)
        return probs / probs.sum()

    def update(self, phi, label_idx):
        """Une étape SGD : minimise la cross-entropie."""
        probs = self.predict(phi)
        for k in range(self.K):
            self.theta[k] -= self.lr * (probs[k] - (k == label_idx)) * phi

    def decide(self, phi):
        """Retourne la méthode la plus probable."""
        return self.METHODS[np.argmax(self.predict(phi))]

    def accuracy_on(self, buffer):
        """Calcule la précision sur le buffer glissant."""
        if not buffer:
            return 0.0
        correct = sum(
            self.decide(ph) == self.METHODS[lb]
            for ph, lb in buffer
        )
        return correct / len(buffer)


def build_features(g, g_prev, s_prev, y_prev, rho_prev, n):
    """
    Vecteur de 5 caractéristiques locales disponibles sans coût supplémentaire.
      phi[0] = log‖∇f_k‖          → distance à l'optimum
      phi[1] = log‖∇f_k - ∇f_{k-1}‖ → variation du gradient
      phi[2] = s_{k-1}ᵀy_{k-1} / ‖s‖² → courbure locale (curvature)
      phi[3] = log(n)              → dimension du problème
      phi[4] = ρ_{k-1}             → qualité du pas précédent
    """
    phi    = np.zeros(5)
    phi[0] = np.log(max(np.linalg.norm(g), 1e-15))
    dg     = g - g_prev if g_prev is not None else g
    phi[1] = np.log(max(np.linalg.norm(dg), 1e-15))
    if s_prev is not None and y_prev is not None:
        ss     = s_prev @ s_prev
        phi[2] = (s_prev @ y_prev) / ss if ss > 1e-15 else 0.0
    phi[3] = np.log(max(n, 1))
    phi[4] = rho_prev if rho_prev is not None else 1.0
    return phi


def run_hyb_s3(prob, W_min=15, W_max=50, delta=1e-8):
    """
    Stratégie 3 : apprentissage en ligne du critère de commutation.
    Phase d'amorçage (k < W_min) : utilise la règle S1.
    Phase d'apprentissage (k ≥ W_min) : décision par classifieur logistique.
    Réentraînement toutes les 5 itérations sur le buffer glissant.
    """
    x = prob["x0"].copy()
    f, grad, hess = prob["f"], prob["grad"], prob["hess"]
    n = len(x)

    H_bfgs = np.eye(n)
    clf    = LogisticClassifier(d=5)
    g0     = grad(x)
    eps_g  = max(1e-3, 0.01 * np.linalg.norm(g0))  # seuil adaptatif S1

    buffer     = []   # [(phi, label_idx), ...]
    g_prev     = None
    s_prev     = y_prev = rho_prev = None
    accuracies = []   # évolution de la précision du classifieur

    n_it = n_eval = 0
    history = {"f": [], "gnorm": [], "method": [], "accuracy": [], "x": []}
    t0 = time.perf_counter()

    for _ in range(MAX_ITER):
        g  = grad(x); n_eval += 1
        gn = np.linalg.norm(g)
        history["f"].append(f(x))
        history["gnorm"].append(gn)
        history["x"].append(x.copy())
        if gn < TOL:
            break

        phi = build_features(g, g_prev, s_prev, y_prev, rho_prev, n)

        # ── Sélection de méthode ──────────────────────────────────────────
        if len(buffer) >= W_min:
            method = clf.decide(phi)
        else:
            # Amorçage : règle S1
            if gn > eps_g:
                method = "GRAD"
            elif is_pos_def(hess(x) + delta*np.eye(n)):
                method = "NEWTON"
            else:
                method = "BFGS"

        history["method"].append(method)
        history["accuracy"].append(clf.accuracy_on(buffer))

        # ── Direction ─────────────────────────────────────────────────────
        if method == "GRAD":
            p = -g
        elif method == "BFGS":
            p = -H_bfgs @ g
        else:   # NEWTON
            p = newton_direction(hess(x), g)

        # ── Pas ───────────────────────────────────────────────────────────
        f0    = f(x)
        alpha = wolfe_line_search(f, grad, x, p, g, f0); n_eval += 1
        s     = alpha * p
        x_new = x + s
        g_new = grad(x_new); n_eval += 1
        y     = g_new - g
        if s @ y > 1e-10:
            H_bfgs = bfgs_update(H_bfgs, s, y)

        # ── Label : méthode effective choisie ─────────────────────────────
        label = LogisticClassifier.METHODS.index(method)
        buffer.append((phi, label))
        if len(buffer) > W_max:
            buffer.pop(0)

        # ── Réentraînement périodique ──────────────────────────────────────
        if len(buffer) >= W_min and n_it % 5 == 0:
            for ph, lb in buffer[-10:]:
                clf.update(ph, lb)

        # ── Ratio de réduction (pour les features suivantes) ──────────────
        df_real = max(f0 - f(x_new), 0)
        df_pred = max(-g @ p, 1e-15)
        rho_prev = df_real / df_pred

        g_prev = g
        s_prev = s
        y_prev = y
        x      = x_new
        n_it  += 1

    return {
        "n_it":    n_it,
        "n_eval":  n_eval,
        "t_wall":  time.perf_counter() - t0,
        "f_val":   f(x),
        "f_err":   abs(f(x) - prob["f_opt"]),
        "success": np.linalg.norm(grad(x)) < TOL * 10,
        "history": history,
        "method":  "HYB-S3",
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. INTERFACE UNIFIÉE
# ══════════════════════════════════════════════════════════════════════════════

RUNNERS = {
    "GRAD":   run_gradient,
    "BFGS":   run_bfgs_scipy,
    "NEWTON": run_newton,
    "LBFGS":  run_lbfgs_scipy,
    "HYB-S1": run_hyb_s1,
    "HYB-S2": run_hyb_s2,
    "HYB-S3": run_hyb_s3,
}


def run_all(prob, methods=None, verbose=False):
    """
    Lance toutes les méthodes (ou celles de la liste) sur un problème.
    Retourne un dict {méthode: résultat}.
    """
    if methods is None:
        methods = list(RUNNERS.keys())
    results = {}
    for m in methods:
        try:
            r = RUNNERS[m](prob)
        except Exception as e:
            r = {"n_it": 9999, "n_eval": 9999, "t_wall": 999.0,
                 "f_val": 1e9, "f_err": 1e9, "success": False,
                 "history": {}, "method": m, "error": str(e)}
        results[m] = r
        if verbose:
            st = "OK  " if r["success"] else "FAIL"
            print(f"  {m:<10} {st}  it={r['n_it']:>5}  "
                  f"t={r['t_wall']:.4f}s  f_err={r['f_err']:.2e}")
    return results


def run_benchmark(problems=None, methods=None, verbose=True):
    """
    Lance le benchmark complet sur tous les problèmes.
    Retourne (problems, results_dict).
    """
    if problems is None:
        problems = build_problems()
    if methods is None:
        methods = list(RUNNERS.keys())

    all_results = {m: [] for m in methods}

    if verbose:
        header = "  ".join(f"{m:>9}" for m in methods)
        print(f"{'Problème':<24} {'n':>5} {'Cat':>4}  {header}")
        print("-" * (24 + 5 + 4 + 3 + len(methods)*11))

    for prob in problems:
        res = run_all(prob, methods, verbose=False)
        row = f"{prob['name']:<24} {prob['n']:>5} {prob['cat']:>4}  "
        for m in methods:
            r  = res[m]
            st = "OK" if r["success"] else "FAIL"
            row += f"  {r['n_it']:>6}/{st}"
            all_results[m].append(r)
        if verbose:
            print(row)

    return problems, all_results


def print_summary(problems, results):
    """Affiche le tableau de synthèse global et par catégorie."""
    methods = [m for m in METHODS if m in results]
    print("\n" + "="*72)
    print("SYNTHÈSE GLOBALE — médianes sur tous les problèmes")
    print("="*72)
    print(f"{'Méthode':<12} {'SR':>6} {'Ñ_it':>8} {'Ñ_eval':>8} "
          f"{'t̃(s)':>10} {'f̃_err':>14}")
    print("-"*60)
    for m in methods:
        rs   = results[m]
        sr   = np.mean([r["success"] for r in rs])
        good = [r for r in rs if r["success"]]
        if not good:
            print(f"{m:<12} {sr:>6.2f}  — aucune convergence —")
            continue
        print(f"{m:<12} {sr:>6.2f} "
              f"{np.median([r['n_it']   for r in good]):>8.0f} "
              f"{np.median([r['n_eval'] for r in good]):>8.0f} "
              f"{np.median([r['t_wall'] for r in good]):>10.4f} "
              f"{np.median([r['f_err']  for r in good]):>14.2e}")

    for cat in sorted(set(p["cat"] for p in problems)):
        idx  = [i for i, p in enumerate(problems) if p["cat"] == cat]
        print(f"\nCatégorie {cat} ({len(idx)} problèmes) :")
        print(f"  {'Méthode':<12} {'SR':>6} {'Ñ_it':>8} {'t̃(s)':>8}")
        print("  " + "-"*36)
        for m in methods:
            rs   = [results[m][i] for i in idx]
            sr   = np.mean([r["success"] for r in rs])
            good = [r for r in rs if r["success"]]
            nit  = np.median([r["n_it"] for r in good]) if good else float("nan")
            tw   = np.median([r["t_wall"] for r in good]) if good else float("nan")
            print(f"  {m:<12} {sr:>6.2f} {nit:>8.0f} {tw:>8.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. VISUALISATION DYNAMIQUE
# ══════════════════════════════════════════════════════════════════════════════

def _setup_style():
    """Configure le style global matplotlib."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family":       "serif",
        "font.size":         11,
        "axes.titlesize":    12,
        "axes.labelsize":    11,
        "legend.fontsize":   9,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "figure.dpi":        150,
        "savefig.dpi":       200,
        "savefig.bbox":      "tight",
    })
    return plt

# Palette de couleurs cohérente avec le rapport
VIZ_COLORS = {
    "GRAD":   "#E74C3C",
    "BFGS":   "#2980B9",
    "NEWTON": "#8E44AD",
    "LBFGS":  "#16A085",
    "HYB-S1": "#1A6E3C",
    "HYB-S2": "#7B3F00",
    "HYB-S3": "#4A235A",
}
VIZ_STYLES = {
    "GRAD":   ("--", "o"),  "BFGS":   ("-.", "s"),
    "NEWTON": (":",  "^"),  "LBFGS":  ("-.", "D"),
    "HYB-S1": ("-",  "o"),  "HYB-S2": ("-",  "s"),
    "HYB-S3": ("-",  "^"),
}
TIMELINE_COLORS = {
    "GRAD": "#E74C3C", "BFGS": "#2980B9", "NEWTON": "#8E44AD"
}


def plot_convergence(results_dict, prob_name="", outdir="figures/", show=False):
    """
    Courbes de convergence : log‖∇f_k‖ et log|f(x_k)−f*| vs itération.
    Trace toutes les méthodes présentes dans results_dict sur le même axe.

    Paramètres
    ----------
    results_dict : dict  {méthode: résultat}  (sortie de run_all)
    prob_name    : str   Nom du problème (pour le titre et le nom de fichier)
    outdir       : str   Dossier de sortie
    show         : bool  Afficher la fenêtre interactive (True en notebook)
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_style()
    import matplotlib.pyplot as mpl_plt

    fig, axes = mpl_plt.subplots(1, 2, figsize=(13, 4.5))

    for ax_idx, (metric, ylabel) in enumerate([
        ("gnorm", r"$\|\nabla f_k\|$"),
        ("f",     r"$f(x_k) - f^*$"),
    ]):
        ax = axes[ax_idx]
        for m in METHODS:
            if m not in results_dict:
                continue
            r = results_dict[m]
            h = r.get("history", {})
            if metric not in h or not h[metric]:
                continue

            vals  = np.array(h[metric])
            if metric == "f":
                vals = np.abs(vals - vals.min()) + 1e-16

            ls, mk = VIZ_STYLES[m]
            lw     = 2.2 if m.startswith("HYB") else 1.2
            alpha  = 1.0 if m.startswith("HYB") else 0.65
            iters  = np.arange(len(vals))

            # Sous-échantillonnage si la courbe est trop longue
            if len(iters) > 200:
                idx   = np.unique(np.linspace(0, len(iters)-1, 200, dtype=int))
                iters = iters[idx]; vals = vals[idx]

            ax.semilogy(iters, np.maximum(vals, 1e-16),
                        ls, color=VIZ_COLORS[m], lw=lw, alpha=alpha,
                        label=m, markersize=3,
                        markevery=max(1, len(iters)//15),
                        zorder=3 if m.startswith("HYB") else 2)

        ax.set_xlabel("Itération $k$")
        ax.set_ylabel(ylabel)
        ax.axhline(1e-6, color="gray", ls=":", lw=0.8, label="TOL")
        ax.grid(True, which="both", alpha=0.2, lw=0.5)
        ax.legend(loc="upper right", framealpha=0.9, ncol=2)

    axes[0].set_title(f"Norme du gradient — {prob_name}")
    axes[1].set_title(f"Erreur sur f — {prob_name}")
    fig.tight_layout(pad=1.5)

    suf  = prob_name.replace(" ", "_").replace("=", "") if prob_name else "prob"
    path = os.path.join(outdir, f"fig_convergence_{suf}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    if show:
        mpl_plt.show()
    mpl_plt.close(fig)
    print(f"  ✓  {path}")
    return path


def plot_timeline(result_hyb, prob_name="", outdir="figures/", show=False):
    """
    Timeline de commutation : trajectoire log‖∇f_k‖ colorée par méthode
    + bandelette inférieure montrant la méthode active à chaque itération.

    Paramètres
    ----------
    result_hyb : dict  Résultat d'un hybride (HYB-S1 ou HYB-S3)
    prob_name  : str   Nom du problème
    outdir     : str   Dossier de sortie
    show       : bool  Afficher la fenêtre interactive
    """
    import os, matplotlib.pyplot as mpl_plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_style()

    h = result_hyb.get("history", {})
    if "method" not in h or "gnorm" not in h:
        print("  ⚠  Pas de données de timeline (history manquant).")
        return None

    methods_used = h["method"]
    gnorms       = h["gnorm"][:len(methods_used)]
    n_iter       = len(methods_used)
    if n_iter == 0:
        print("  ⚠  Timeline vide.")
        return None

    fig, (ax_top, ax_bot) = mpl_plt.subplots(
        2, 1, figsize=(12, 5.5),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True
    )

    iters  = np.arange(n_iter)
    log_gn = np.log10(np.maximum(gnorms, 1e-16))

    # Tracé segment par segment (couleur = méthode active)
    for i in range(n_iter - 1):
        c = TIMELINE_COLORS.get(methods_used[i], "#555555")
        ax_top.plot([iters[i], iters[i+1]], [log_gn[i], log_gn[i+1]],
                    color=c, lw=1.8, solid_capstyle="round")
    ax_top.scatter(iters, log_gn,
                   c=[TIMELINE_COLORS.get(m, "#555") for m in methods_used],
                   s=15, zorder=5, linewidths=0)
    ax_top.axhline(np.log10(1e-6), color="gray", ls=":", lw=1)
    ax_top.set_ylabel(r"$\log_{10}\|\nabla f_k\|$")
    ax_top.set_title(
        f"Timeline de commutation — {result_hyb.get('method','?')} "
        f"sur {prob_name}"
    )
    ax_top.grid(True, alpha=0.2, lw=0.5)

    patches = [mpatches.Patch(color=TIMELINE_COLORS[m], label=m)
               for m in ["GRAD", "BFGS", "NEWTON"]]
    patches.append(Line2D([0],[0], color="gray", ls=":", lw=1,
                          label="TOL = 1e-6"))
    ax_top.legend(handles=patches, loc="upper right", framealpha=0.9)

    # Bandelette de méthodes
    for i in range(n_iter):
        c = TIMELINE_COLORS.get(methods_used[i], "#555")
        ax_bot.barh(0, 1, left=i, color=c, height=0.8, align="center")
    ax_bot.set_xlim(0, n_iter); ax_bot.set_ylim(-0.5, 0.5)
    ax_bot.set_yticks([]); ax_bot.set_xlabel("Itération $k$")

    # Annotations de phase
    changes = ([0] +
               [i for i in range(1, n_iter) if methods_used[i] != methods_used[i-1]] +
               [n_iter])
    for j in range(len(changes) - 1):
        s, e = changes[j], changes[j+1]
        ax_bot.text((s+e)/2, 0, methods_used[s],
                    ha="center", va="center",
                    fontsize=7.5, color="white", fontweight="bold")

    fig.tight_layout(pad=1.2)
    suf  = prob_name.replace(" ", "_").replace("=", "") if prob_name else "hyb"
    path = os.path.join(outdir, f"fig_timeline_{suf}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    if show:
        mpl_plt.show()
    mpl_plt.close(fig)
    print(f"  ✓  {path}")
    return path


def plot_animation(results_rosen2d, outdir="figures/", fps=10, show=False):
    """
    Animation GIF de la trajectoire de convergence sur Rosenbrock 2D.
    Chaque méthode est tracée en couleur distincte sur le paysage de f.

    Paramètres
    ----------
    results_rosen2d : dict  {méthode: résultat} sur Rosen-n2
    outdir          : str   Dossier de sortie
    fps             : int   Images par seconde du GIF
    show            : bool  Afficher la fenêtre interactive

    Retourne le chemin du fichier GIF généré.
    """
    import os
    import matplotlib.pyplot as mpl_plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_style()

    # Paysage de Rosenbrock
    xs = np.linspace(-2.0, 1.5, 300)
    ys = np.linspace(-0.5, 3.0, 300)
    X, Y = np.meshgrid(xs, ys)
    Z    = np.log1p(100*(Y - X**2)**2 + (1 - X)**2)

    # Méthodes avec trajectoire disponible
    active = {m: r for m, r in results_rosen2d.items()
              if r.get("success") and "x" in r.get("history", {})}

    if not active:
        print("  ⚠  Aucune trajectoire disponible pour l'animation.")
        return None

    n_frames = max(len(r["history"]["x"]) for r in active.values())

    fig, ax = mpl_plt.subplots(figsize=(8, 6))
    cf = ax.contourf(X, Y, Z, levels=40, cmap="YlOrBr", alpha=0.7)
    mpl_plt.colorbar(cf, ax=ax, label=r"$\log(1+f(x))$", shrink=0.8)
    ax.contour(X, Y, Z, levels=15, colors="white", linewidths=0.3, alpha=0.4)
    ax.plot(1.0, 1.0, "*", color="black", ms=12, zorder=10, label="Optimum")
    ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
    ax.set_title("Animation de convergence — Rosenbrock 2D")

    lines  = {}
    points = {}
    for m, r in active.items():
        ls, mk = VIZ_STYLES[m]
        line,  = ax.plot([], [], ls, color=VIZ_COLORS[m], lw=1.5,
                         alpha=0.85, label=m)
        pt,    = ax.plot([], [], mk, color=VIZ_COLORS[m], ms=6, zorder=5)
        lines[m]  = line
        points[m] = pt

    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    iter_txt = ax.text(0.98, 0.02, "", transform=ax.transAxes,
                       ha="right", va="bottom", fontsize=9, color="white",
                       bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.5))

    def init():
        for m in active:
            lines[m].set_data([], [])
            points[m].set_data([], [])
        iter_txt.set_text("")
        return list(lines.values()) + list(points.values()) + [iter_txt]

    def update(frame):
        for m, r in active.items():
            traj = r["history"]["x"]
            k    = min(frame, len(traj) - 1)
            xs_t = [p[0] for p in traj[:k+1]]
            ys_t = [p[1] for p in traj[:k+1]]
            lines[m].set_data(xs_t, ys_t)
            if traj:
                points[m].set_data([traj[k][0]], [traj[k][1]])
        iter_txt.set_text(f"it. {frame}")
        return list(lines.values()) + list(points.values()) + [iter_txt]

    anim = FuncAnimation(fig, update, frames=n_frames,
                         init_func=init, blit=True, interval=1000//fps)

    path_gif = os.path.join(outdir, "fig_animation.gif")
    anim.save(path_gif, writer=PillowWriter(fps=fps))
    print(f"  ✓  {path_gif}")

    # Frame finale en PNG
    update(n_frames - 1)
    path_png = os.path.join(outdir, "fig_animation_final.png")
    fig.savefig(path_png)
    if show:
        mpl_plt.show()
    mpl_plt.close(fig)
    print(f"  ✓  {path_png}")
    return path_gif


def plot_profiles(problems, results, outdir="figures/", show=False):
    """
    Profils de performance Dolan-Moré sur N_eval et t_wall.
    Courbe plus haute = méthode préférable pour ce seuil τ.

    Paramètres
    ----------
    problems : list   Catalogue de problèmes (sortie de build_problems)
    results  : dict   {méthode: [résultats]}  (sortie de run_benchmark)
    outdir   : str    Dossier de sortie
    show     : bool   Afficher la fenêtre interactive
    """
    import os, matplotlib.pyplot as mpl_plt
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_style()

    methods = [m for m in METHODS if m in results]

    def _profile(data, tau_max=100, n_pts=500):
        taus     = np.logspace(0, np.log10(tau_max), n_pts)
        n_prob   = len(next(iter(data.values())))
        profiles = {m: np.zeros(n_pts) for m in methods}
        for p in range(n_prob):
            vals  = {m: data[m][p] for m in methods}
            finit = [v for v in vals.values() if np.isfinite(v)]
            if not finit:
                continue
            best = min(finit)
            for m in methods:
                ratio = vals[m] / best if np.isfinite(vals[m]) else np.inf
                for i, tau in enumerate(taus):
                    if ratio <= tau:
                        profiles[m][i] += 1
        for m in methods:
            profiles[m] /= n_prob
        return taus, profiles

    fig, axes = mpl_plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, xlabel, title in [
        (axes[0], "n_eval",
         r"$\tau$ (facteur / meilleur $N_{\nabla}$)",
         r"Profil sur $N_{\nabla}$"),
        (axes[1], "t_wall",
         r"$\tau$ (facteur / meilleur $t_{\rm wall}$)",
         r"Profil sur $t_{\rm wall}$"),
    ]:
        data = {m: [r[key] if r["success"] else np.inf
                    for r in results[m]]
                for m in methods}
        taus, profiles = _profile(data)
        for m in methods:
            ls, _ = VIZ_STYLES[m]
            lw    = 2.4 if m.startswith("HYB") else 1.2
            alpha = 1.0 if m.startswith("HYB") else 0.60
            ax.semilogx(taus, profiles[m],
                        color=VIZ_COLORS[m], linestyle=ls,
                        linewidth=lw, alpha=alpha, label=m,
                        zorder=3 if m.startswith("HYB") else 2)
        ax.set_xlim(1, 100); ax.set_ylim(0, 1.05)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"Fraction résolus $\rho_s(\tau)$")
        ax.axhline(1.0, color="gray", lw=0.6, ls=":")
        ax.grid(True, which="both", alpha=0.2, lw=0.5)
        ax.legend(loc="lower right", framealpha=0.9)
        ax.set_title(title)

    fig.tight_layout(pad=1.5)
    path = os.path.join(outdir, "fig_profiles.pdf")
    fig.savefig(path); fig.savefig(path.replace(".pdf", ".png"))
    if show:
        mpl_plt.show()
    mpl_plt.close(fig)
    print(f"  ✓  {path}")
    return path


def plot_dashboard(problems, results, outdir="figures/", show=False):
    """
    Dashboard 2×3 de synthèse :
      ligne 1 : taux de succès | N_it médian | t_wall médian
      ligne 2 : profil N_eval  | profil t_wall | rang moyen

    Paramètres
    ----------
    problems : list   Catalogue de problèmes
    results  : dict   {méthode: [résultats]}
    outdir   : str    Dossier de sortie
    show     : bool   Afficher la fenêtre interactive
    """
    import os, matplotlib.pyplot as mpl_plt
    import matplotlib.gridspec as gridspec
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_style()

    methods = [m for m in METHODS if m in results]
    colors  = [VIZ_COLORS[m] for m in methods]
    n_meth  = len(methods)
    n_prob  = len(problems)

    fig = mpl_plt.figure(figsize=(16, 9))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.35)

    # ── Taux de succès ──────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    sr_vals = [np.mean([r["success"] for r in results[m]]) for m in methods]
    bars = ax.bar(range(n_meth), sr_vals, color=colors, width=0.6)
    ax.set_xticks(range(n_meth))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Taux de succès (SR)"); ax.set_ylim(0, 1.2)
    ax.axhline(1.0, color="gray", ls=":", lw=0.8)
    ax.set_title("Taux de succès global")
    for b, v in zip(bars, sr_vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.0%}",
                ha="center", va="bottom", fontsize=8)

    # ── N_it médian ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    med_it = [np.median([r["n_it"] for r in results[m] if r["success"]]) or np.nan
              for m in methods]
    bars = ax.bar(range(n_meth), med_it, color=colors, width=0.6)
    ax.set_xticks(range(n_meth))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(r"$\tilde{N}_{it}$ (médiane)"); ax.set_yscale("log")
    ax.set_title("Itérations médianes")
    for b, v in zip(bars, med_it):
        if not np.isnan(v):
            ax.text(b.get_x()+b.get_width()/2, v*1.1, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8)

    # ── t_wall médian ───────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    med_t = [np.median([r["t_wall"]*1000 for r in results[m] if r["success"]]) or np.nan
             for m in methods]
    bars = ax.bar(range(n_meth), med_t, color=colors, width=0.6)
    ax.set_xticks(range(n_meth))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(r"$\tilde{t}_{\rm wall}$ (ms)"); ax.set_yscale("log")
    ax.set_title("Temps CPU médian")
    for b, v in zip(bars, med_t):
        if not np.isnan(v):
            ax.text(b.get_x()+b.get_width()/2, v*1.1, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)

    # ── Profils (réutilise la logique interne) ───────────────────────────────
    def _profile(data, tau_max=100, n_pts=400):
        taus  = np.logspace(0, np.log10(tau_max), n_pts)
        n_pb  = len(next(iter(data.values())))
        profs = {m: np.zeros(n_pts) for m in methods}
        for p in range(n_pb):
            vals  = {m: data[m][p] for m in methods}
            finit = [v for v in vals.values() if np.isfinite(v)]
            if not finit:
                continue
            best = min(finit)
            for m in methods:
                ratio = vals[m] / best if np.isfinite(vals[m]) else np.inf
                for i, tau in enumerate(taus):
                    if ratio <= tau:
                        profs[m][i] += 1
        for m in methods:
            profs[m] /= n_pb
        return taus, profs

    for col_idx, (key, xlabel, title) in enumerate([
        ("n_eval", r"$\tau$ / meilleur $N_{\nabla}$", r"Profil $N_{\nabla}$"),
        ("t_wall", r"$\tau$ / meilleur $t_{\rm wall}$", r"Profil $t_{\rm wall}$"),
    ]):
        ax = fig.add_subplot(gs[1, col_idx])
        data = {m: [r[key] if r["success"] else np.inf for r in results[m]]
                for m in methods}
        taus, profs = _profile(data)
        for m in methods:
            ls, _ = VIZ_STYLES[m]
            lw    = 2.2 if m.startswith("HYB") else 1.0
            alpha = 1.0 if m.startswith("HYB") else 0.55
            ax.semilogx(taus, profs[m], color=VIZ_COLORS[m],
                        linestyle=ls, linewidth=lw, alpha=alpha, label=m)
        ax.set_xlim(1, 100); ax.set_ylim(0, 1.05)
        ax.set_xlabel(xlabel); ax.set_ylabel(r"$\rho_s(\tau)$")
        ax.axhline(1.0, color="gray", lw=0.5, ls=":")
        ax.grid(True, which="both", alpha=0.2, lw=0.4)
        ax.legend(loc="lower right", framealpha=0.85, fontsize=7)
        ax.set_title(title)

    # ── Rang moyen sur N_it ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    ranks = {m: [] for m in methods}
    for i in range(n_prob):
        vals_i = {m: results[m][i]["n_it"] if results[m][i]["success"] else 1e9
                  for m in methods}
        for rank, m in enumerate(sorted(vals_i, key=lambda x: vals_i[x]), 1):
            ranks[m].append(rank)
    mean_ranks = [np.mean(ranks[m]) for m in methods]
    bars = ax.barh(range(n_meth), mean_ranks, color=colors, height=0.6)
    ax.set_yticks(range(n_meth)); ax.set_yticklabels(methods, fontsize=9)
    ax.set_xlabel("Rang moyen (1 = meilleur)")
    ax.set_title(r"Rang moyen sur $N_{it}$")
    ax.axvline(1.0, color="gray", ls=":", lw=0.8)
    for b, v in zip(bars, mean_ranks):
        ax.text(v+0.05, b.get_y()+b.get_height()/2, f"{v:.1f}",
                va="center", fontsize=8)

    fig.suptitle(
        "Dashboard — Méthodes hybrides vs baselines",
        fontsize=13, fontweight="bold", y=1.01
    )
    path = os.path.join(outdir, "fig_dashboard.pdf")
    fig.savefig(path); fig.savefig(path.replace(".pdf", ".png"))
    if show:
        mpl_plt.show()
    mpl_plt.close(fig)
    print(f"  ✓  {path}")
    return path


def make_all_figures(problems, results, outdir="figures/", animate=True):
    """
    Génère toutes les figures en une seule commande.
    À appeler après run_benchmark().

    Paramètres
    ----------
    problems : list   Catalogue de problèmes
    results  : dict   {méthode: [résultats]}
    outdir   : str    Dossier de sortie (créé si absent)
    animate  : bool   Générer l'animation GIF (plus lent)
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    print(f"\nGénération des figures dans '{outdir}/' ...")

    # 1. Animation sur Rosenbrock 2D
    if animate:
        print("\n[1/5] Animation GIF — Rosenbrock 2D")
        idx2d = next((i for i, p in enumerate(problems)
                      if p["name"] == "Rosen-n2"), None)
        if idx2d is not None:
            res2d = {m: results[m][idx2d] for m in results
                     if idx2d < len(results[m])}
            plot_animation(res2d, outdir=outdir)
        else:
            print("  ⚠  Rosen-n2 non trouvé — animation ignorée.")
    else:
        print("[1/5] Animation ignorée (animate=False)")

    # 2. Courbes de convergence — Rosenbrock n=10
    print("\n[2/5] Courbes de convergence — Rosenbrock n=10")
    idx10 = next((i for i, p in enumerate(problems)
                  if p["name"] == "Rosen-n10"), None)
    if idx10 is not None:
        res10 = {m: results[m][idx10] for m in results
                 if idx10 < len(results[m])}
        plot_convergence(res10, "Rosenbrock n=10", outdir=outdir)

    # 3. Timeline HYB-S1 — Rosenbrock n=10
    print("\n[3/5] Timeline de commutation — HYB-S1")
    if idx10 is not None and "HYB-S1" in results:
        plot_timeline(results["HYB-S1"][idx10], "Rosenbrock n=10", outdir=outdir)

    # 4. Profils Dolan-Moré
    print("\n[4/5] Profils de performance Dolan-Moré")
    plot_profiles(problems, results, outdir=outdir)

    # 5. Dashboard de synthèse
    print("\n[5/5] Dashboard de synthèse")
    plot_dashboard(problems, results, outdir=outdir)

    print(f"\nFigures générées :")
    for fname in sorted(os.listdir(outdir)):
        if fname.startswith("fig_"):
            size = os.path.getsize(os.path.join(outdir, fname))
            print(f"  {outdir}{fname:<45} {size//1024:>4} Ko")


# ══════════════════════════════════════════════════════════════════════════════
# 9. COMPARAISON AUTOMATISÉE + EXPORT CSV
# ══════════════════════════════════════════════════════════════════════════════

def export_csv(problems, results, path="resultats_benchmark.csv"):
    """
    Exporte tous les résultats dans un fichier CSV.
    Colonnes : probleme, n, cat, methode, success, N_it, N_eval, t_wall_s, f_err
    """
    methods = [m for m in METHODS if m in results]
    lines   = ["probleme,n,cat,methode,success,N_it,N_eval,t_wall_s,f_err"]
    for i, prob in enumerate(problems):
        for m in methods:
            r  = results[m][i]
            ok = 1 if r["success"] else 0
            lines.append(
                f"{prob['name']},{prob['n']},{prob['cat']},{m},"
                f"{ok},{r['n_it']},{r['n_eval']},"
                f"{r['t_wall']:.6f},{r['f_err']:.6e}"
            )
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"  CSV exporté → {path}  ({len(lines)-1} lignes)")
    return path


def analyse_comparative(problems, results):
    """
    Analyse statistique complète :
    - Gains relatifs par rapport à BFGS
    - Classement final par rang moyen sur N_it, N_eval, t_wall
    - Conclusion automatique
    """
    methods = [m for m in METHODS if m in results]
    ref_m   = "BFGS"

    print("\n" + "═"*70)
    print("ANALYSE COMPARATIVE")
    print("═"*70)

    # ── Gains relatifs vs BFGS ────────────────────────────────────────────
    if ref_m in results:
        print(f"\nGains relatifs vs {ref_m} "
              f"(paires convergées par les deux méthodes) :\n")
        print(f"{'Méthode':<12} {'ΔN_it%':>9} {'Δt_wall%':>10} {'SR':>6}")
        print("-" * 42)
        for m in methods:
            if m == ref_m:
                continue
            pairs_it = [(results[ref_m][i]["n_it"], results[m][i]["n_it"])
                        for i in range(len(problems))
                        if results[ref_m][i]["success"] and results[m][i]["success"]]
            pairs_t  = [(results[ref_m][i]["t_wall"], results[m][i]["t_wall"])
                        for i in range(len(problems))
                        if results[ref_m][i]["success"] and results[m][i]["success"]]
            if not pairs_it:
                continue
            gain_it = np.median([(a-b)/max(a,1e-9)*100 for a, b in pairs_it])
            gain_t  = np.median([(a-b)/max(a,1e-9)*100 for a, b in pairs_t])
            sr_m    = np.mean([r["success"] for r in results[m]])
            marker  = " ←" if m.startswith("HYB") else ""
            print(f"{m:<12} {gain_it:>+8.1f}% {gain_t:>+9.1f}%  "
                  f"{sr_m:.2f}{marker}")

    # ── Classement par rang moyen ─────────────────────────────────────────
    n_prob = len(problems)
    rank_acc = {met: {m: [] for m in methods}
                for met in ["n_it", "n_eval", "t_wall"]}
    for met in rank_acc:
        for i in range(n_prob):
            vals_i = {m: results[m][i][met] if results[m][i]["success"] else 1e12
                      for m in methods}
            for rank, m in enumerate(sorted(vals_i, key=lambda x: vals_i[x]), 1):
                rank_acc[met][m].append(rank)

    mean_ranks = {m: np.mean([np.mean(rank_acc[met][m])
                              for met in ["n_it", "n_eval", "t_wall"]])
                  for m in methods}
    sorted_m = sorted(mean_ranks, key=lambda x: mean_ranks[x])

    print(f"\n{'Rang':>5}  {'Méthode':<12} {'Score':>8}  {'Type'}")
    print("-" * 40)
    for rank, m in enumerate(sorted_m, 1):
        mtype = "HYBRIDE ★" if m.startswith("HYB") else "baseline"
        print(f"{rank:>5}.  {m:<12} {mean_ranks[m]:>8.2f}  {mtype}")

    best    = sorted_m[0]
    best_h  = next((m for m in sorted_m if m.startswith("HYB")), None)
    sr_all  = {m: np.mean([r["success"] for r in results[m]]) for m in methods}
    best_sr = max(sr_all, key=sr_all.get)

    print(f"\n  Meilleure méthode globale : {best}")
    if best_h and best_h != best:
        print(f"  Meilleur hybride          : {best_h}")
    print(f"  Meilleur taux de succès   : {best_sr} ({sr_all[best_sr]:.0%})")


def run_full_comparison(quick=False, animate=True,
                        outdir="figures/",
                        csv_path="resultats_benchmark.csv"):
    """
    Point d'entrée unique pour la comparaison automatisée complète.
    Lance le benchmark, affiche la synthèse, génère les figures et le CSV.

    Paramètres
    ----------
    quick    : bool  Si True, utilise seulement les catégories A et B
    animate  : bool  Générer l'animation GIF
    outdir   : str   Dossier pour les figures
    csv_path : str   Chemin du fichier CSV de résultats
    """
    import time as _time

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Comparaison automatisée — Méthodes hybrides d'optimisation  ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    all_problems = build_problems()
    if quick:
        problems = [p for p in all_problems if p["cat"] in ("A", "B")]
        print(f"Mode rapide : {len(problems)} problèmes (cat. A + B)\n")
    else:
        problems = all_problems
        print(f"Benchmark complet : {len(problems)} problèmes\n")

    t0 = _time.perf_counter()
    problems, results = run_benchmark(problems, verbose=True)
    print(f"\nTemps benchmark : {_time.perf_counter()-t0:.1f}s")

    print_summary(problems, results)
    analyse_comparative(problems, results)
    export_csv(problems, results, csv_path)
    make_all_figures(problems, results, outdir=outdir, animate=animate)

    return problems, results


# ══════════════════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    # Mode test rapide si argument --quick
    quick   = "--quick"   in sys.argv
    no_anim = "--no-anim" in sys.argv

    if "--test" in sys.argv:
        # Test minimal : un seul problème
        print("=== Test unitaire — Rosenbrock n=10 ===\n")
        prob = next(p for p in build_problems() if p["name"] == "Rosen-n10")
        results = run_all(prob, verbose=True)
        print("\nTerminé.")
    else:
        run_full_comparison(quick=quick, animate=not no_anim)