# Formulation mathématique du CVRP (flotte hétérogène fixe)

## 1. Données

| Symbole | Signification |
|---|---|
| $V = \{0, 1, \dots, n\}$ | nœuds ; $0$ = dépôt (Gare Casa Oasis), $V_c = \{1,\dots,n\}$ = clients |
| $A = \{(i,j) \in V^2 : i \neq j\}$ | arcs (graphe **orienté** : la matrice routière OSRM est asymétrique) |
| $d_{ij}$ | distance routière OSRM de $i$ vers $j$ (km) |
| $t_{ij}$ | durée de parcours OSRM de $i$ vers $j$ (s), calculée et affichée, non optimisée |
| $q_i$ | demande du client $i$ ($q_0 = 0$), issue du benchmark |
| $K = \{1,\dots,m\}$ | véhicules disponibles (A-n32-k5 : $m = 5$) |
| $Q_k$ | capacité du véhicule $k$ (par défaut : capacité du benchmark, modifiable par véhicule) |

## 2. Variables

- $x_{ijk} \in \{0,1\}$ : vaut 1 si le véhicule $k$ emprunte l'arc $(i,j)$ ;
- $y_{ik} \in \{0,1\}$ : vaut 1 si le client $i$ est servi par le véhicule $k$ ;
- $u_{ik} \ge 0$ : charge cumulée du véhicule $k$ après la visite de $i$ (variable MTZ).

## 3. Modèle (formulation à trois indices)

$$\min \; \sum_{k \in K} \sum_{(i,j) \in A} d_{ij}\, x_{ijk}$$

sous les contraintes

$$\sum_{k \in K} y_{ik} = 1 \qquad \forall i \in V_c \tag{1}$$

$$\sum_{j \in V,\, j \ne i} x_{ijk} = \sum_{j \in V,\, j \ne i} x_{jik} = y_{ik} \qquad \forall i \in V,\ \forall k \in K \tag{2}$$

$$\sum_{j \in V_c} x_{0jk} \le 1 \qquad \forall k \in K \tag{3}$$

$$\sum_{i \in V_c} q_i\, y_{ik} \le Q_k \qquad \forall k \in K \tag{4}$$

$$u_{jk} \ge u_{ik} + q_j - Q_k\,(1 - x_{ijk}) \qquad \forall i \in V,\ \forall j \in V_c,\ i \ne j,\ \forall k \in K \tag{5}$$

$$q_i\, y_{ik} \le u_{ik} \le Q_k\, y_{ik} \qquad \forall i \in V_c,\ \forall k \in K \tag{6}$$

$$x_{ijk} \in \{0,1\},\quad y_{ik} \in \{0,1\},\quad u_{0k} = 0 \tag{7}$$

- (1) chaque client est servi par exactement un véhicule ;
- (2) conservation du flot : un véhicule qui sert $i$ y entre et en sort une fois ; pour
  $i = 0$, $y_{0k}$ indique si le véhicule $k$ est utilisé ;
- (3) chaque véhicule effectue au plus une tournée, qui part du dépôt et y revient ;
- (4) la charge d'une tournée ne dépasse pas la capacité de son véhicule ;
- (5)–(6) Miller–Tucker–Zemlin : élimination des sous-tours ne passant pas par le dépôt,
  et bornes sur la charge cumulée.

Dans le cas homogène ($Q_k = Q$ pour tout $k$), les véhicules sont interchangeables et
on retrouve le CVRP classique à deux indices, avec $\sum_j x_{0j} \le m$.

## 4. Fonction objectif pénalisée (commune à l'AG et à l'ACO)

Les métaheuristiques explorent aussi des solutions qui violent (4). Une solution
$s = (R_1, \dots, R_r)$, avec $r \le m$ et $R_\ell = (0, c_1, \dots, c_p, 0)$, est évaluée par
la fonction de `core/objective_function.py` :

$$f(s) = \sum_{\ell=1}^{r} \sum_{(i,j) \in R_\ell} d_{ij} \;+\; \lambda \sum_{\ell=1}^{r}
\max\!\left(0,\; L_\ell - Q_{\pi(\ell)}\right), \qquad L_\ell = \sum_{i \in R_\ell} q_i$$

- $\pi$ affecte les tournées aux véhicules : la tournée la plus chargée va au plus grand
  véhicule, et ainsi de suite. Comme $x \mapsto \max(0,x)$ est convexe, cet appariement trié
  minimise le dépassement total parmi toutes les affectations.
- $\lambda = 2 \max_{i,j} d_{ij}$ (km par unité de dépassement) : une seule unité de
  dépassement coûte plus que n'importe quel aller-retour, ce qui pousse fortement la recherche
  vers les solutions réalisables.
- Les contraintes (1), (2), (3) et le départ / retour au dépôt sont garantis par
  construction et revérifiés par `core/constraints.py`.

## 5. Résolution

- **AG** : chromosome = permutation des clients (« giant tour »). La procédure **Split**
  (Prins, 2004) découpe la permutation en au plus $m$ tournées consécutives par
  programmation dynamique par couches :
  $V_k(j) = \min_{i<j} \big[V_{k-1}(i) + c(i,j)\big]$, où $c(i,j)$ est le coût pénalisé de la
  tournée qui sert les positions $i+1..j$. La fitness d'un individu vaut $f(s)$.
- **ACO** : règle de transition
  $p_{ij} = \tau_{ij}^\alpha \eta_{ij}^\beta / \sum_{l \in \mathcal{N}_i} \tau_{il}^\alpha \eta_{il}^\beta$,
  avec $\eta_{ij} = 1/d_{ij}$. $\mathcal{N}_i$ = clients non visités dont la demande tient
  dans la capacité restante ; si $\mathcal{N}_i = \emptyset$, la fourmi revient au dépôt et
  passe au véhicule suivant. Mise à jour :
  $\tau \leftarrow (1-\rho)\tau + \sum_a Q/f(s_a) + e\,Q/f(s^*)$.

## 6. Projection géographique (géographie ≠ optimisation)

Le modèle est résolu sur la matrice **routière** OSRM des points projetés. Le plan cartésien
(Q2) garde les coordonnées d'origine du benchmark. La projection est affine :
$p_{geo} = p_{Oasis} + \mathrm{diag}(s_E, s_N)\, M\, (p_{bench} - p_{dépôt})$, où $M$ est une
symétrie du carré. Le dépôt du benchmark tombe exactement sur la Gare Casa Oasis. Tous les
points restent dans le rectangle des 40 points réels élargi de 10 %. Les points sont ensuite
recalés sur la route la plus proche (OSRM `nearest`).
