# Méthodes hybrides d'optimisation : gradient, Newton et quasi-Newton (BFGS)
 
Framework Python qui combine trois directions de descente (gradient, Newton, BFGS) et choisit à chaque itération celle qui convient le mieux à l'état courant de l'optimisation. Trois stratégies de commutation sont implémentées et comparées à quatre méthodes classiques sur un benchmark de **33 problèmes** (dimensions de 2 à 1 000).
 
> Projet 3 du module APNL, INSEA, filière Sciences de la Décision et Recherche Opérationnelle (2A). Rapport complet : [`rapport_de_projet_APNL.pdf`](rapport_de_projet_APNL.pdf).
 
## Principe
 
On minimise une fonction `f : R^n → R` avec des itérations `x_{k+1} = x_k + α_k p_k`, où le pas `α_k` vérifie les conditions de Wolfe fortes et où la direction `p_k` est choisie parmi :
 
| Direction | Coût par itération | Convergence | Limite |
|---|---|---|---|
| Gradient `-∇f` | O(n) | Linéaire | Lente sur les fonctions mal conditionnées |
| Newton `-(∇²f)⁻¹∇f` | O(n³) | Quadratique (locale) | Instable loin de la solution |
| BFGS | O(n²) | Superlinéaire | Approximation du Hessien inverse |
 
### Les trois stratégies
 
- **HYB-S1 - distance à l'optimum :** gradient tant que `‖∇f‖ > ε_g`, puis Newton si le Hessien est défini positif (test de Cholesky), sinon BFGS. Le seuil est adaptatif : `ε_g = max(10⁻³, 0,01·‖∇f(x₀)‖)`. L'approximation BFGS est mise à jour à chaque itération, quelle que soit la méthode active.
- **HYB-S2 - ratio coût-bénéfice :** choisit la méthode qui maximise la réduction prédite de `f` divisée par son coût. Les coûts initiaux valent 1 (gradient), 2 (BFGS) et `max(1, (n/50)²)` (Newton), puis sont mis à jour par moyenne glissante exponentielle (β = 0,1) à partir des temps mesurés.
- **HYB-S3 - apprentissage en ligne :** une régression logistique multinomiale, entraînée par SGD, choisit la méthode à partir de 5 caractéristiques locales : `log‖∇f‖`, `log‖Δ∇f‖`, la courbure `sᵀy/‖s‖²`, `log n` et le ratio de réduction de l'itération précédente. Pendant les 15 premières itérations, la règle S1 sert d'amorçage.
### Méthodes de référence
 
Gradient (recherche linéaire de Wolfe), Newton régularisé (recherche linéaire de Wolfe), BFGS et L-BFGS-B de SciPy.
 
## Benchmark
 
Arrêt lorsque `‖∇f‖ < 10⁻⁶`, avec au plus 2 000 itérations.
 
| Catégorie | Problèmes | Nombre | Dimension |
|---|---|---|---|
| A | Quadratiques à Hessien défini positif (conditionnement 10, 100, 1 000) | 12 | 10 à 200 |
| B | Rosenbrock généralisée et Dixon-Price (non convexes) | 13 | 2 à 500 |
| C | Grandes quadratiques (conditionnement 10³, 10⁴, 10⁵) | 8 | 200 à 1 000 |
 
## Résultats
 
Résultats obtenus en exécutant `framework.py` sur les 33 problèmes. SR est le taux de succès ; les médianes portent sur les exécutions réussies.
 
| Méthode | SR | Itérations (méd.) | Évaluations (méd.) | Temps (méd., s) |
|---|---|---|---|---|
| GRAD | 0,48 | 264 | 528 | 0,0156 |
| BFGS | 0,67 | 67 | 81 | 0,0110 |
| NEWTON | 0,94 | **1** | **3** | **0,0009** |
| LBFGS | 0,88 | 69 | 129 | 0,0036 |
| **HYB-S1** | **1,00** | 36 | 109 | 0,0106 |
| HYB-S2 | 0,45 | 218 | 655 | 0,0602 |
| HYB-S3 | 0,67 | 32 | 97 | 0,0117 |
 
**Taux de succès par catégorie**
 
| Méthode | A (quadratiques) | B (non convexes) | C (grande dimension) |
|---|---|---|---|
| GRAD | 0,83 | 0,46 | 0,00 |
| BFGS | 1,00 | 0,54 | 0,38 |
| NEWTON | 1,00 | 0,85 | 1,00 |
| LBFGS | 1,00 | 0,69 | 1,00 |
| **HYB-S1** | 1,00 | **1,00** | 1,00 |
| HYB-S2 | 0,83 | 0,38 | 0,00 |
| HYB-S3 | 0,83 | 0,92 | 0,00 |
 
![Synthèse du benchmark](figures/fig_dashboard.png)
 
**Ce qu'il faut retenir**
 
- **HYB-S1 est la seule méthode qui résout les 33 problèmes.** Newton échoue sur Dixon-Price en dimension 200 et 500, BFGS sur 11 problèmes et L-BFGS sur 4.
- **L'intérêt de S1 est la robustesse, pas la vitesse.** Sur les quadratiques, Newton converge en une itération parce que le Hessien est constant : il est donc le plus rapide quand il converge (meilleur nombre d'itérations sur 26 problèmes sur 33). Sur la catégorie B, la plus difficile, S1 atteint 100 % de succès contre 85 % pour Newton et 54 % pour BFGS.
- **S1 est plus efficace que BFGS :** sur les problèmes résolus par les deux, il demande environ 57 % d'itérations en moins et 58 % de temps en moins (valeurs médianes).
- **S2 et S3 sont moins robustes.** S2 échoue sur 18 problèmes ; S3 échoue sur toute la catégorie C et sur 3 autres problèmes.
### Timeline de commutation (S1 sur Rosenbrock, n = 10)
 
S1 résout le problème en 32 itérations : gradient (itérations 1 à 7), Newton (8), BFGS (9 à 10), puis Newton jusqu'à la convergence (11 à 32).
 
![Timeline de commutation](figures/fig_timeline_Rosenbrock_n10.png)
 
### Sensibilité au seuil ε_g (catégorie B, stratégie S1)
 
| Seuil | SR | Itérations (méd.) |
|---|---|---|
| 0,1 × ‖∇f(x₀)‖ | 1,00 | 52 |
| **0,01 × ‖∇f(x₀)‖ (défaut)** | **1,00** | **36** |
| 0,001 × ‖∇f(x₀)‖ | 1,00 | 71 |
| Fixe = 10⁻³ (sans adaptation) | 0,46 | 166 |
 
Un seuil adaptatif est essentiel : avec un seuil fixe à 10⁻³, S1 échoue sur tous les problèmes de Rosenbrock et sur Dixon-Price en dimension 500, car il reste trop longtemps en mode gradient, qui converge très lentement sur ces problèmes.
 
> Les chiffres ci-dessus sont ceux produits par le code fourni. Le rapport PDF contient des valeurs légèrement différentes pour certaines méthodes.
 
## Installation et exécution
 
```bash
pip install numpy scipy matplotlib
python framework.py --test                # test sur un seul problème (Rosenbrock n = 10)
python framework.py --quick --no-anim     # catégories A et B uniquement, sans animation
python framework.py --no-anim             # benchmark complet (33 problèmes), sans animation
python framework.py                       # benchmark complet avec animation GIF (nécessite Pillow)
```
 
Le benchmark complet prend environ 16 minutes sur une machine à un seul cœur : la catégorie C (jusqu'à n = 1 000) est la plus lente.
 
Fichiers produits :
 
- `resultats_benchmark.csv` : résultat de chaque méthode sur chaque problème (succès, itérations, évaluations, temps, erreur sur `f`)
- `figures/` : courbes de convergence, timeline de commutation, profils de performance de Dolan-Moré et tableau de bord de synthèse (PDF et PNG)
## Utiliser le framework sur vos propres problèmes
 
Un problème est un dictionnaire contenant la fonction, son gradient, son Hessien et un point de départ :
 
```python
import numpy as np
from framework import run_all, run_hyb_s1
 
prob = {
    "name": "mon-probleme", "n": 2, "cat": "B",
    "f":    lambda x: (x[0] - 1)**2 + 10 * (x[1] - x[0]**2)**2,
    "grad": lambda x: np.array([2*(x[0] - 1) - 40*x[0]*(x[1] - x[0]**2),
                                20*(x[1] - x[0]**2)]),
    "hess": lambda x: np.array([[2 - 40*(x[1] - 3*x[0]**2), -40*x[0]],
                                [-40*x[0], 20]]),
    "x0":   np.array([-1.2, 1.0]),
    "f_opt": 0.0,           # valeur optimale connue (sert au calcul de l'erreur)
}
 
resultats = run_all(prob, verbose=True)   # toutes les méthodes
r = run_hyb_s1(prob)                      # une seule méthode
```
 
- Chaque méthode renvoie le même dictionnaire : `n_it`, `n_eval`, `t_wall`, `f_val`, `f_err`, `success`, `history`.
- Pour ajouter une méthode, écrire une fonction `run_ma_methode(prob)` qui renvoie ce dictionnaire et l'ajouter à `RUNNERS` (et à `METHODS` pour les tableaux de synthèse).
- Pour changer la tolérance ou le budget, modifier `TOL` et `MAX_ITER` en tête du fichier.
- Le Hessien doit être fourni : le code n'utilise pas de différentiation automatique.
## Limites
 
- **S3 s'entraîne sur ses propres décisions** : l'étiquette d'une itération est la méthode effectivement choisie (d'abord par la règle S1), et non la méthode la plus efficace. Le classifieur imite donc surtout S1 plutôt que de découvrir une meilleure règle.
- **S2 mesure le coût sur la recherche linéaire seulement**, pas sur le calcul de la direction, et compare ce temps en millisecondes à des coûts statiques sans unité. Cela explique en partie ses mauvais résultats.
- **Les critères de succès diffèrent légèrement** : les méthodes écrites dans ce projet comptent un succès si `‖∇f‖ < 10⁻⁵`, tandis que BFGS et L-BFGS-B de SciPy utilisent leur propre indicateur de succès. Une partie des échecs de BFGS sur Dixon-Price peut venir de cet indicateur.
- **Les problèmes de la catégorie C sont des quadratiques**, pour lesquelles Newton converge en une itération. Ils ne permettent donc pas de montrer le coût de Newton en grande dimension.
- **Les temps dépendent de la machine** et de la parallélisation de NumPy.
- **Les résultats théoriques du rapport** (convergence globale, superlinéaire et quadratique) sont des idées de preuve, pas des preuves complètes.
## Contenu du dépôt
 
- `framework.py` : fonctions test, méthodes de référence, stratégies hybrides, benchmark, figures
- `rapport_de_projet_APNL.pdf` : rapport complet
- `resultats_benchmark.csv` et `figures/` : résultats et figures générés par le code
- `README.md` : ce fichier
## Références
 
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2e éd., Springer, 2006.
- E. D. Dolan, J. J. Moré, « Benchmarking optimization software with performance profiles », *Mathematical Programming*, 91(2), 2002.
- R. S. Dembo, S. C. Eisenstat, T. Steihaug, « Inexact Newton methods », *SIAM Journal on Numerical Analysis*, 19(2), 1982.
- R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, « A limited memory algorithm for bound constrained optimization », *SIAM Journal on Scientific Computing*, 16(5), 1995.
## Équipe
 
Soulaymane JOUDI, Taha MADANI, Ismail ABOUTALIB, Ahmed Hatim NAJI.
 
Contact : sjoudi@insea.ac.ma
 
