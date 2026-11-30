# Projet VRP — Transcription de l'énoncé

Transcription intégrale de l'énoncé papier, dans l'ordre logique du document. Les annotations manuscrites sont indiquées entre crochets.

**PROJET D'INGÉNIERIE — CYCLE INGÉNIEUR & LOGISTIQUE INTELLIGENTE**

## Ingénierie de l'Optimisation Combinatoire, Routage Réel (OSRM) et Jumeau Numérique (VRP)

*Métaheuristiques (AG & ACO) • Optimisation d'Hyperparamètres (Agentic AI / Optuna / Keras Tuner) • Stack Desktop (PyQt5 / Tkinter, OSRM, Folium)*

## 1. Contexte et Problématique Industrielle

Dans le cadre de la transition vers la logistique intelligente (Smart Logistics / Industrie 4.0), les opérateurs de transport et de distribution urbaine cherchent à automatiser la planification de leurs tournées tout en intégrant les contraintes topologiques et routières réelles des villes.

Après une première maîtrise théorique et pratique sur le Problème du Voyageur de Commerce (TSP), ce projet confronte les élèves-ingénieurs à un cas industriel de référence : le **VRP (Vehicle Routing Problem)** avec contraintes de capacité de véhicules et de flotte hétérogène (CVRP). Les étudiants devront concevoir, développer et valider une **application desktop native en Python (PyQt5 ou Tkinter)**, couplée à un moteur de calcul d'itinéraires routiers réels (**OSRM**) et à un module de visualisation cartographique interactive (**Folium**), le tout prolongé par un Jumeau Numérique opérationnel.

## 2. Objectifs Pédagogiques et Techniques

- **Maîtrise des métaheuristiques avancées :** Implémenter, adapter au VRP et comparer deux approches majeures : l'Algorithme Génétique (AG) et l'Optimisation par Colonie de Fourmis (ACO).

- **Intégration d'un moteur de routage réel (OSRM) :** Remplacer les approximations euclidiennes par des matrices de coûts routiers réels (distances kilométriques et temps de parcours) extraites du réseau viaire via Open Source Routing Machine.

- **Stratégies de réglage des hyperparamètres (HPO) au choix :** Concevoir et comparer trois paradigmes de tuning :

  - **Option IA Agentique :** Système multi-agents (Agent Web, Agent Scholar, Agent Données Locales / Maroc) supervisé par un Agent Orchestrateur qui raisonne et délivre le verdict final des hyperparamètres.

  - **Option Automatisée :** Recherche bayésienne ou par grille via les frameworks Optuna ou Keras Tuner \[manuscrit : *de TensorFlow*\].

  - **Option Manuelle :** Interface experte permettant l'ajustement fin des paramètres.

- **Architecture applicative lourde (Desktop) :** Développer une interface ergonomique multi-onglets sous PyQt5 sont soulignés à la main\] gérant l'exécution asynchrone (multithreading) et intégrant un Jumeau Numérique.

## 3. Spécifications Fonctionnelles de l'Application Desktop

L'application doit être développée en Python pur avec une interface graphique native (PyQt5 ou Tkinter) et s'appuyer sur des instances de référence du VRP (notamment **N32K5** — 32 nœuds, 5 véhicules — et **N68K10** — 68 nœuds, 10 véhicules) projetées sur la ville cible choisie. Elle est structurée autour de **deux onglets principaux**.

### 3.1. Onglet 1 : Le Poste de Commande d'Optimisation (Architecture à 4 Quadrants)

**Quadrant 1 : Paramétrage, Instances & HPO**

- **Sélection des données VRP :** Choix de la ville cible, sélection des instances (N32K5, N68K10,N300K13) ou génération de points, avec un bouton « Générer » calculant les matrices de distances via OSRM.

- **Choix de l'Algorithme :** Sélection initiale entre ACO (Ant Colony Optimization) et AG (Algorithme Génétique). \[manuscrit : *avec visualisation des HPO*\]

- **Module HPO au choix :** Si Agentic AI : affichage des pronostics des 3 agents spécialisés (Agent Web, Agent Scholar, Agent Morocco/Local Data), suivi du raisonnement de l'Agent Orchestrateur donnant le verdict final des meilleurs HPO. Alternatives : réglage via Optuna, Keras Tuner ou saisie manuelle.

- **Exécution & Suivi :** Bouton « Lancer l'optimisation » couplé à une barre de progression dynamique (thread dédié pour ne pas figer l'interface).

**Quadrant 2 : Plan Cartésien et Distribution**

- **Visualisation 2D :** Représentation sur plan cartésien du dépôt central et des points de livraison.

- **Identification & Tournées :** Affichage de tags numérotés pour chaque point de distribution et coloration distincte par véhicule/tournée afin de vérifier visuellement le partitionnement.

**Quadrant 3 : Convergence et Évolution des Distributions**

- **Courbe de convergence :** Suivi en temps réel de la fonction objectif (minimisation de la distance/temps total et pénalités de capacité) au fil des itérations ou générations.

- **Courbe d'évolution des distributions :** Visualisation de l'évolution de la charge transportée par véhicule et de l'équilibrage des tournées (respect de la capacité maximale K).

**Quadrant 4 : Cartographie Géographique Réelle (OSRM & Folium)**

- **Rendu Folium intégré :** Projection des tournées optimisées sur une carte interactive Folium embarquée dans l'interface desktop (via QWebEngineView sous PyQt5 ou navigateur/composant dédié sous Tkinter).

- **Routage réel OSRM :** Tracé des véritables itinéraires routiers (polylignes OSRM) empruntant les axes de la ville choisie, en lieu et place des segments à vol d'oiseau.

### 3.2. Onglet 2 : Le Jumeau Numérique (Digital Twin) de la Distribution

Le second onglet est dédié à la simulation opérationnelle et dynamique de la flotte de véhicules déployée sur le réseau routier réel de la ville choisie avec utilisation de la bibliothèque digital_twin.py :

- **Animation spatio-temporelle de la flotte :** Simulation en temps accéléré du départ des véhicules depuis le dépôt, progression le long des tracés OSRM, et desserte séquentielle des clients.

- **Tableau de bord des KPIs temps réel :** Indicateurs dynamiques incluant le taux de remplissage des camions, l'avancement des livraisons (%), la distance cumulée, le temps de parcours et l'estimation des émissions carbone.

- **Simulation d'aléas et résilience :** Possibilité d'injecter des perturbations en cours d'exécution (congestion ou fermeture d'un axe routier via OSRM, ajout d'un client urgent) afin d'évaluer la robustesse et la capacité de ré-optimisation des solutions issues de l'AG ou de l'ACO.

## 4. Architecture Technique Recommandée

| Couche Applicative        | Technologies et Bibliothèques Imposées / Recommandées                                                                          |
|---------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| Interface Graphique (IHM) | PyQt5 (recommandé pour QTabWidget, QThread, QWebEngineView) ou Tkinter.                                                        |
| Routage & Cartographie    | OSRM (API HTTP locale Docker ou serveur de démo) + Folium + Matplotlib / PyQtGraph (Quadrants 2 & 3).                          |
| Moteur d'Optimisation     | Python (NumPy, SciPy) — Implémentation propre des opérateurs AG (croisement OX/PMX, mutation) et ACO (phéromones, visibilité). |
| Module HPO & IA Agentique | Frameworks LLM / Multi-agents (LangChain, CrewAI ou API directe) pour les 3 agents + Orchestrateur ; Optuna et Keras Tuner.    |

## 5. Livrables et Critères d'Évaluation

- **1. Dépôt Git & Code Source Modulaire :** Code Python structuré (séparation stricte entre le moteur VRP, les connecteurs OSRM/Folium, les agents HPO et la vue PyQt5/Tkinter), accompagné d'un fichier requirements.txt et d'un guide d'installation.

- **2. Rapport Technique d'Ingénierie (15 à 20 pages) :** Formulation mathématique du CVRP, justification des choix d'implémentation (AG vs ACO), analyse comparative des performances sur les instances N32K5 et N68K10, et étude critique de la pertinence des hyperparamètres recommandés par l'IA Agentique face à Optuna et Keras Tuner.

- **3. Soutenance et Démonstration Live :** Démonstration complète de l'application desktop, incluant le dialogue des agents HPO, le calcul d'itinéraires réels via OSRM et la simulation de perturbations dans le Jumeau Numérique.

*Document pédagogique — Département Génie Industriel, Informatique & Recherche Opérationnelle*

**MASTER PROMPT — Intelligent VRP Optimization & Digital Twin Platform**

**1. ROLE AND OBJECTIVE**

Act as a Senior Python Software Architect, Operations Research Engineer, Optimization Specialist, and Desktop Application Developer.

Your mission is to DESIGN, DEVELOP, TEST, AND DOCUMENT a complete engineering-grade desktop application for solving the Capacitated Vehicle Routing Problem (CVRP).

The application must combine:

- Combinatorial optimization using Genetic Algorithms (GA) and Ant Colony Optimization (ACO).

- Real-world road routing using OSRM.

- Hyperparameter Optimization (HPO), including an Agentic AI approach.

- Interactive geographic visualization using Folium.

- A dynamic Digital Twin simulating the distribution fleet.

- A professional native desktop interface using PyQt5.

This is an academic engineering project, not a simple demonstration or a static dashboard. All principal functionalities must be backed by actual working implementations.

Do not generate a superficial prototype with decorative buttons, simulated optimization results, or hardcoded KPIs.

**2. TECHNOLOGY STACK**

Use the following architecture:

**Core language:** Python 3.11+

**Desktop interface:**

- PyQt5

- QThread for asynchronous operations

- QWebEngineView for embedding interactive maps

- Qt Designer is optional.

**Optimization and computation:**

- NumPy

- SciPy

- Pandas

- Matplotlib or PyQtGraph

**Routing and geographic visualization:**

- OSRM API

- Folium

- GeoPandas (if necessary)

- Geopy

- OpenStreetMap data

**Hyperparameter optimization:**

- Optuna for automated optimization

- Custom manual configuration

- LangChain or direct LLM API integration for Agentic AI

**Data management:**

- JSON / CSV

- SQLite for persistent experiment history

**Development:**

- Modular Python architecture

- requirements.txt

- .env for API keys

- Logging and exception handling

**3. FUNCTIONAL REQUIREMENTS**

**MODULE A — CVRP DATA GENERATION AND MANAGEMENT**

Implement a complete data management module.

The user must be able to:

1.  Select a target city.

2.  Select an existing VRP benchmark instance:

    - N32K5: 32 nodes, 5 vehicles.

    - N68K10: 68 nodes, 10 vehicles.

    - N300K13: 300 nodes, 13 vehicles.

3.  Generate random customer locations when desired.

4.  Define the central depot.

5.  Assign customer demands.

6.  Configure heterogeneous vehicle capacities.

7.  Generate the distance and travel-time matrices through OSRM.

Important:

- Separate geographic coordinates from optimization coordinates.

- Use actual road-network distances and travel times whenever OSRM is available.

- Implement a fallback mechanism for unavailable OSRM services.

- Clearly distinguish real road distances from approximated distances.

- Validate the generated instances before optimization.

**MODULE B — OPTIMIZATION ENGINE**

Implement two independent optimization algorithms.

**B1. Genetic Algorithm (GA)**

Implement a proper Genetic Algorithm adapted to CVRP.

Required components:

- Chromosome representation for vehicle routes.

- Population initialization.

- Fitness evaluation.

- Selection strategies.

- Order Crossover (OX) or Partially Matched Crossover (PMX).

- Mutation operators.

- Elitism.

- Capacity constraint handling.

- Penalty functions for infeasible solutions.

- Stopping criteria.

- Convergence tracking.

The algorithm must produce:

- Best solution.

- Individual vehicle routes.

- Total distance.

- Total travel time.

- Vehicle utilization.

- Fitness evolution across generations.

**B2. Ant Colony Optimization (ACO)**

Implement an actual Ant Colony Optimization algorithm.

Required components:

- Pheromone matrix.

- Heuristic visibility matrix.

- Ant solution construction.

- Probabilistic customer selection.

- Pheromone evaporation.

- Pheromone reinforcement.

- Capacity-aware route construction.

- Feasibility checks.

- Iteration-based convergence tracking.

Expose the following parameters:

- Number of ants.

- Alpha.

- Beta.

- Evaporation rate (rho).

- Initial pheromone.

- Number of iterations.

Both algorithms must use the same problem instances and objective function to allow a fair comparison.

**MODULE C — HYPERPARAMETER OPTIMIZATION (HPO)**

Create a dedicated HPO subsystem with three configuration modes.

**Mode 1: Agentic AI — Multi-Agent Architecture**

This is a major feature of the project.

Develop four logical agents:

**Agent 1 — Web Research Agent**

- Collect relevant optimization recommendations from reliable technical sources.

- Research GA and ACO hyperparameter configurations.

- Provide source references when possible.

**Agent 2 — Scholar Agent**

- Analyze scientific literature and research findings.

- Identify recommended parameter ranges.

- Explain the theoretical justification behind its recommendations.

**Agent 3 — Morocco / Local Data Agent**

- Analyze the characteristics of the selected instance.

- Consider the number of nodes, number of vehicles, demand distribution, capacity constraints, and geographic characteristics.

- Produce instance-specific parameter recommendations.

**Agent 4 — Orchestrator Agent**

- Receive the recommendations from the three specialized agents.

- Compare their proposals.

- Identify disagreements.

- Evaluate the relevance of the proposed configurations.

- Produce a final recommended configuration with explicit reasoning.

Display the individual recommendations and the final verdict in the application.

IMPORTANT:  
Do not fabricate research results or pretend that an external agent has performed research when no API or data source is available.

Use a modular agent architecture with clear interfaces, configurable LLM providers, and graceful fallback behavior.

**Mode 2: Automated HPO — Optuna**

Implement Bayesian hyperparameter optimization using Optuna.

The system must:

- Define parameter search spaces.

- Execute multiple optimization trials.

- Evaluate each configuration using the actual CVRP optimization engine.

- Record trial results.

- Identify the best configuration.

- Display optimization history and parameter importance.

Support both GA and ACO.

**Mode 3: Manual Configuration**

Allow expert users to configure the algorithm parameters manually.

Provide:

- Parameter controls.

- Valid parameter ranges.

- Default configurations.

- Parameter descriptions.

- Configuration validation.

All three modes must ultimately return a configuration usable by the optimization engine.

**MODULE D — DESKTOP APPLICATION: OPTIMIZATION CONTROL CENTER**

Create a professional PyQt5 application with two main tabs.

**TAB 1: OPTIMIZATION CONTROL CENTER**

Design a four-quadrant interface.

**Quadrant 1 — Configuration, Instances and HPO**

Include:

- City selection.

- Benchmark instance selection.

- Customer generation controls.

- Vehicle configuration.

- Algorithm selection (GA / ACO).

- HPO mode selection.

- Algorithm parameter controls.

- Agent recommendation panel.

- Start Optimization button.

- Dynamic progress bar.

- Execution status.

**Quadrant 2 — Cartesian Distribution Visualization**

Display:

- Central depot.

- Customer nodes.

- Numbered customer labels.

- Vehicle-specific route colors.

- Customer-to-vehicle assignments.

- Final optimized route distribution.

Use Matplotlib or PyQtGraph.

**Quadrant 3 — Optimization Performance**

Provide two real-time charts:

1.  Convergence chart:

    - Best objective value per iteration/generation.

    - Average population fitness where applicable.

    - Best-so-far evolution.

2.  Vehicle distribution chart:

    - Vehicle loads.

    - Vehicle capacities.

    - Utilization percentages.

    - Load balancing across vehicles.

The charts must update during optimization without freezing the GUI.

**Quadrant 4 — Geographic Routing**

Embed an interactive Folium map through QWebEngineView.

Display:

- Depot location.

- Customer locations.

- Numbered markers.

- Vehicle-specific route colors.

- Actual OSRM road polylines.

- Route distance and estimated travel time.

The map must represent real road-network routes, not straight-line connections.

**MODULE E — DIGITAL TWIN**

Create the second main tab: DIGITAL TWIN — DISTRIBUTION SIMULATION.

The objective is to transform the optimized static routes into a dynamic operational simulation.

Implement:

**1. Fleet Animation**

- Display all vehicles at the depot initially.

- Simulate vehicle departure.

- Move vehicles along their OSRM route geometries.

- Simulate sequential customer deliveries.

- Track each vehicle's progress.

- Display completed and pending deliveries.

Use time acceleration to control the simulation speed.

**2. Real-Time KPI Dashboard**

Display dynamically updated metrics:

- Fleet occupancy rate.

- Delivery completion percentage.

- Cumulative distance.

- Elapsed travel time.

- Estimated CO2 emissions.

- Completed deliveries.

- Remaining deliveries.

- Individual vehicle status.

Calculate the indicators from simulation state, not hardcoded values.

**3. Disruption and Resilience Simulation**

Allow users to inject operational disruptions:

- Road congestion.

- Road closure.

- Addition of an urgent customer.

- Vehicle availability changes.

The application must evaluate the impact of disruptions on the current distribution plan.

Implement a re-optimization mechanism using GA or ACO when applicable.

Clearly distinguish simulated disruptions from actual live traffic information.

**4. SOFTWARE ARCHITECTURE**

Maintain a strict separation of concerns.

Use the following proposed project structure:

vrp_digital_twin/  
│  
├── main.py  
├── requirements.txt  
├── README.md  
├── .env.example  
│  
├── config/  
│ ├── settings.py  
│ └── defaults.py  
│  
├── core/  
│ ├── models.py  
│ ├── vrp_instance.py  
│ ├── constraints.py  
│ ├── objective_function.py  
│ └── fitness.py  
│  
├── optimization/  
│ ├── genetic_algorithm.py  
│ ├── ant_colony.py  
│ ├── operators.py  
│ └── optimizer_manager.py  
│  
├── routing/  
│ ├── osrm_client.py  
│ ├── distance_matrix.py  
│ ├── route_geometry.py  
│ └── fallback_router.py  
│  
├── hpo/  
│ ├── hpo_manager.py  
│ ├── optuna_optimizer.py  
│ ├── manual_config.py  
│ └── agents/  
│ ├── web_agent.py  
│ ├── scholar_agent.py  
│ ├── morocco_agent.py  
│ └── orchestrator.py  
│  
├── visualization/  
│ ├── cartesian_plot.py  
│ ├── convergence_plot.py  
│ └── folium_map.py  
│  
├── digital_twin/  
│ ├── simulation_engine.py  
│ ├── vehicle.py  
│ ├── events.py  
│ ├── disruptions.py  
│ └── kpi_engine.py  
│  
├── gui/  
│ ├── main_window.py  
│ ├── optimization_tab.py  
│ ├── digital_twin_tab.py  
│ ├── widgets/  
│ └── workers/  
│  
├── data/  
│ ├── instances/  
│ ├── experiments/  
│ └── cache/  
│  
├── tests/  
│ ├── test_ga.py  
│ ├── test_aco.py  
│ ├── test_constraints.py  
│ ├── test_routing.py  
│ └── test_simulation.py  
│  
└── utils/  
├── logger.py  
└── validators.py

You may refine this structure when technically justified, but preserve the modular separation.

**5. UI/UX DESIGN REQUIREMENTS**

The application must look like a professional industrial logistics optimization platform.

Design direction:

- Modern industrial software aesthetic.

- Clean and structured interface.

- Professional typography.

- Neutral backgrounds.

- Subtle accent colors.

- Clear data visualization.

- Consistent spacing and alignment.

- Intuitive navigation.

- High information density without visual clutter.

Avoid:

- Generic web dashboard aesthetics.

- Excessive gradients.

- Decorative elements without functional value.

- Oversized empty cards.

- Fake metrics.

- Non-functional controls.

The application must be usable on a standard desktop screen.

**6. ENGINEERING AND VALIDATION REQUIREMENTS**

Implement robust error handling and validation.

Important technical constraints:

- Never freeze the PyQt5 main thread during optimization, routing, or simulation.

- Use QThread workers and appropriate Qt signals.

- Handle OSRM request failures and timeouts.

- Cache routing requests when possible.

- Validate capacity constraints.

- Avoid duplicate or missing customers.

- Ensure that every customer is assigned to exactly one vehicle.

- Verify that every vehicle route starts and ends at the depot.

- Keep GA and ACO objective evaluation consistent.

- Separate optimization results from visualization logic.

Implement unit tests for the core algorithms and constraints.

Add benchmarking capabilities to compare GA and ACO using identical instances, objective functions, and evaluation conditions.

**7. DEVELOPMENT WORKFLOW**

Follow an incremental engineering workflow.

**PHASE 1 — Project Analysis and Foundation**

- Inspect the existing workspace.

- Identify existing code and preserve reusable components.

- Initialize the project structure.

- Create the environment and dependencies.

- Define the CVRP mathematical model.

**PHASE 2 — Optimization Engine**

- Implement the VRP data structures.

- Implement capacity constraints.

- Implement GA.

- Implement ACO.

- Validate both algorithms on small instances.

**PHASE 3 — Routing Integration**

- Implement OSRM connectivity.

- Generate distance and duration matrices.

- Integrate real road geometries.

- Implement caching and fallback behavior.

**PHASE 4 — HPO**

- Implement manual tuning.

- Integrate Optuna.

- Develop the four-agent architecture.

- Integrate the HPO results with GA and ACO.

**PHASE 5 — Desktop GUI**

- Implement the PyQt5 main window.

- Develop the four optimization quadrants.

- Integrate real-time charts.

- Integrate Folium maps.

- Implement asynchronous execution.

**PHASE 6 — Digital Twin**

- Implement vehicle movement.

- Implement delivery events.

- Implement dynamic KPIs.

- Implement disruption injection.

- Implement re-optimization.

**PHASE 7 — Testing and Documentation**

- Test all modules.

- Validate benchmark instances.

- Compare GA and ACO.

- Test the complete user workflow.

- Write the installation guide.

- Document the architecture and algorithms.

**8. EXECUTION RULES**

Before writing code:

1.  Inspect the existing workspace.

2.  Understand the project requirements.

3.  Establish the architecture.

4.  Identify technical dependencies and potential integration problems.

5.  Present a concise implementation plan.

Then start implementing the project.

Do not stop after generating the architecture or a collection of empty files.

Implement real functionality progressively, test each module, fix errors, and integrate the components.

Do not silently replace a requested feature with a simplified mockup.

When an external API, LLM provider, or routing service requires credentials, explain the configuration requirements and provide a functional alternative where possible.

Use clean, typed, documented Python code.

Keep the application runnable throughout development.

**9. FINAL ACCEPTANCE CRITERIA**

The project is considered functional only when a user can:

1.  Launch the native desktop application.

2.  Select or generate a CVRP instance.

3.  Generate real road-distance and travel-time matrices using OSRM.

4.  Select GA or ACO.

5.  Configure hyperparameters manually, through Optuna, or through the Agentic AI architecture.

6.  Run the optimization without freezing the interface.

7.  Observe convergence and vehicle load distribution.

8.  Visualize the optimized routes on a Cartesian plane.

9.  Display the actual road routes on an interactive geographic map.

10. Launch the Digital Twin simulation.

11. Observe vehicle movement and dynamic delivery KPIs.

12. Inject operational disruptions.

13. Evaluate the impact and re-optimize the distribution plan.

Start by inspecting the workspace and presenting the implementation plan. Then proceed with the actual development, prioritizing a working end-to-end application over superficial visual completeness.
