# PROMPT — Plateforme CVRP + Jumeau numérique (Sidi Maarouf, Casablanca)

L'énoncé complet du professeur est dans `ENONCE_VRP.md` (il contient aussi un "master prompt" en anglais). Ce fichier-ci **prime** sur le master prompt en cas de différence.

## 0. Contexte et règles du dossier

- Tu travailles dans ce **nouveau dossier** `vrp_digital_twin/`. Crée-y toi-même un nouveau `.venv`, un `requirements.txt`, un `.gitignore` (`.env`, `.venv/`, `__pycache__/`, `*.log`, caches) et un `.env.example`.
- **Clés API** : crée toi-même le fichier `.env` de ce dossier en recopiant les lignes `GEMINI_API_KEY` (et `GROQ_API_KEY` si elle existe) depuis `C:\Users\HP\Downloads\TSP_40_depart\TSP_40\.env`. Fais-le par script, **sans jamais afficher la valeur des clés** dans le terminal, les logs ou tes messages. Confirme seulement « clé Gemini copiée : oui/non ».
- Un projet précédent existe dans `C:\Users\HP\Downloads\TSP_40_depart\TSP_40` (TSP résolu par AG et par ACO, Tkinter). **Ne modifie RIEN dans ce dossier.** Lis-le et **recopie** dans le nouveau projet ce qui est réutilisable, en l'adaptant :
  - client OSRM + cache de matrices ;
  - les 40 points GPS réels (`data/input/points_tsp40.csv`) : ils servent à définir la zone d'étude et le dépôt ;
  - opérateurs AG (OX/PMX, mutations, sélection) et moteur Ant System ;
  - Optuna, KerasTuner (backend Keras déjà résolu), agents via le SDK Google Antigravity avec outil de recherche DuckDuckGo et décision de secours Python.
- Avant de coder, présente en 10-15 lignes : ce que tu réutilises, ce que tu crées, et les risques techniques.

## 1. Le problème : CVRP

- Un dépôt unique, K véhicules, chaque client a une demande, chaque véhicule a une capacité. Chaque client est servi par exactement un véhicule ; chaque tournée part du dépôt et y revient ; la charge d'une tournée ne dépasse pas la capacité du véhicule.
- Objectif : minimiser la distance routière totale OSRM (km). Le temps de parcours OSRM est calculé et affiché aussi. Pénalité de capacité pour les solutions infaisables, **identique pour l'AG et l'ACO** (même fonction objectif dans `core/objective_function.py`).
- Flotte hétérogène : capacités modifiables véhicule par véhicule dans l'interface (par défaut, la capacité du benchmark pour tous).
- Rédige la formulation mathématique du CVRP dans `docs/modele_cvrp.md` (elle servira au rapport).

## 2. Instances et projection sur la ville

- **N32K5** = instance officielle CVRPLIB **A-n32-k5** (Augerat) : télécharge le fichier `.vrp` officiel (coordonnées, demandes, capacité) et cite la source dans le README.
- **N68K10** et **N300K13** : vérifie s'il existe une instance officielle CVRPLIB qui correspond exactement à ces tailles. Si oui, utilise-la. Si non, **dis-le-moi clairement**, propose l'instance officielle la plus proche, et n'invente pas silencieusement de données.
- **Projection** : transforme les coordonnées du benchmark par une transformation affine dans la zone d'étude (rectangle englobant des 40 points réels : Aïn Chock / Sidi Maarouf / Bouskoura). Le dépôt du benchmark est placé sur la **Gare Casa Oasis** (33.5547245, -7.6315443). Chaque point projeté est ensuite recalé sur la route la plus proche avec le service OSRM `nearest`. Conserve les coordonnées d'origine du benchmark ET les coordonnées GPS projetées (géographie ≠ optimisation).
- Les demandes et capacités restent celles du benchmark.
- Bouton « Générer » : génération aléatoire de N clients dans la zone, avec graine, demandes aléatoires, recalage OSRM.

## 3. OSRM

- Matrices distance (m) ET durée (s) via OSRM `table`, géométries via `route` avec `overview=full` et `continue_straight=false`.
- Le serveur public limite le nombre de coordonnées par requête : découpe la matrice en blocs (`sources` / `destinations`) pour 69 ou 301 points, avec pause entre les requêtes, tentatives limitées et **cache disque par instance**. Aucun appel OSRM pendant l'optimisation.
- Si OSRM est indisponible : message clair. Une distance de secours (haversine × coefficient de détour) n'est autorisée que si elle est **affichée comme approximation** partout.

## 4. Algorithmes (sur la même instance et la même fonction objectif)

- **AG pour CVRP** : chromosome = permutation des clients (« giant tour ») découpée en tournées par la procédure **Split** (Prins, 2004) en respectant les capacités ; OX ou PMX ; mutations swap/inversion ; sélection tournoi et roulette ; élitisme ; graine.
- **ACO pour CVRP** : construction des tournées par les fourmis avec retour au dépôt quand le prochain client ne tient plus dans la capacité restante ; phéromone, visibilité 1/d, évaporation ρ, dépôt, τ0, nombre de fourmis, α, β, itérations ; graine.
- Validation systématique de chaque solution (clients tous servis une fois, capacités, départ/retour au dépôt). Tests unitaires sur petites instances.
- Vectorise avec NumPy : N300K13 doit rester utilisable (dis-moi les temps mesurés).

## 5. Interface PyQt5 — Onglet 1 « Poste de commande d'optimisation » (4 quadrants)

Vérifie d'abord que **PyQt5 + PyQtWebEngine** s'installent avec la version de Python choisie pour le nouveau `.venv` (prends une version de Python compatible si nécessaire). S'ils ne s'installent pas, **arrête-toi et demande-moi** avant de passer à PyQt6.

- **Q1 — Paramétrage, instances, HPO** : ville (Casablanca – Sidi Maarouf), instance (N32K5 / N68K10 / N300K13 / générée), bouton Générer (+ matrices OSRM), tableau des véhicules et capacités, choix de l'algorithme (AG / ACO), choix du mode HPO (Manuel / Optuna / KerasTuner / IA agentique), paramètres de l'algorithme choisi avec bornes et valeurs par défaut, panneau des pronostics des agents et du verdict de l'orchestrateur, bouton « Lancer l'optimisation », barre de progression, statut.
- **Q2 — Plan cartésien** : dépôt, clients numérotés, une couleur par véhicule, tournées tracées.
- **Q3 — Convergence et distribution** : courbe de convergence en temps réel (meilleur, moyenne si applicable) ET graphique de charge par véhicule (charge, capacité, % d'utilisation).
- **Q4 — Carte réelle** : Folium dans `QWebEngineView`, dépôt, marqueurs numérotés, une couleur par véhicule, polylignes OSRM réelles, distance et durée par tournée. Les tuiles OSM doivent se charger (sers la carte via un petit serveur local, pas en `file://`).
- Calculs dans des `QThread` avec signaux Qt : l'interface ne gèle jamais. Style industriel sobre.

## 6. Onglet 2 « Jumeau numérique »

- Animation des véhicules le long des géométries OSRM en temps accéléré, livraisons séquentielles.
- KPI calculés à partir de l'état de la simulation : taux de remplissage, % de livraisons, distance cumulée, temps écoulé, CO2 estimé (facteur d'émission documenté), livraisons faites / restantes, état de chaque véhicule.
- Perturbations : congestion (multiplicateur de durée sur une zone ou un arc), fermeture de route, client urgent, véhicule indisponible. Impact affiché et ré-optimisation AG ou ACO. Toujours indiquer que les perturbations sont **simulées**.

## 7. HPO

- **Manuel** : contrôles avec bornes et descriptions.
- **Optuna** : AG et ACO, trials évalués sur plusieurs graines, historique et importance des paramètres.
- **KerasTuner** : oracle (RandomSearch ou BayesianOptimization) avec Tuner personnalisé dont `run_trial` lance l'AG ou l'ACO ; pas de faux réseau de neurones.
- **IA agentique** : 4 agents via le SDK Google Antigravity (clé `GEMINI_API_KEY` dans `.env`) : Agent Web (outil de recherche DuckDuckGo réel, sources citées et vérifiées), Agent Scholar (analyse théorique), Agent Maroc / Données locales (calcule en Python les caractéristiques de l'instance : N, K, demandes, taux de remplissage, dispersion géographique, puis recommande), Orchestrateur (compare, liste les désaccords, verdict justifié). JSON validé par Python, 60 s max par agent, décision de secours Python si l'orchestrateur échoue, validation humaine avant le run.

## 8. Livraison en versions

### VERSION 1 — à faire maintenant
- Projet, `.venv`, dépendances, structure modulaire.
- Instances N32K5 (+ N68K10 / N300K13 si disponibles), projection, recalage, matrices OSRM en cache.
- AG et ACO pour le CVRP, fonctionnels.
- Onglet 1 complet avec le **mode Manuel**. Les modes Optuna, KerasTuner et IA agentique sont visibles mais grisés « (V2) ».
- Onglet 2 présent avec la mention « Jumeau numérique — V3 ».
- Tests : uniquement les tests unitaires du cœur (contraintes, AG, ACO), lancés **une seule fois** à la fin. Un seul vrai run AG et un seul vrai run ACO sur N32K5 pour vérifier.
- Lance l'application et donne-moi la commande exacte pour la relancer. README avec installation Windows.
- **Ne commence pas la V2 sans mon accord.**

### VERSION 2 — plus tard : Optuna, KerasTuner, IA agentique, comparaison AG / ACO sur N32K5 et N68K10.
### VERSION 3 — plus tard : jumeau numérique complet avec perturbations et ré-optimisation.

## 9. Règles
- Aucune donnée inventée présentée comme réelle (points, distances, résultats, sources).
- Aucune clé API dans le code, les logs ou les fichiers suivis.
- Messages d'erreur clairs en français.
- Travaille efficacement : pas de vérifications répétées inutiles.
