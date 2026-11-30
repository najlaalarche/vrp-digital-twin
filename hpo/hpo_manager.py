"""Point d'entrée unique de l'HPO : get_config(...) renvoie des paramètres prêts pour run_ga / run_aco.

Modes : « Manuel », « Optuna », « KerasTuner », « IA agentique ». Quel que soit le mode, le résultat
contient `params` (GAParams ou ACOParams validés, avec la graine du run) et un rapport détaillé.
En mode IA agentique, `requires_human_validation` est vrai : l'interface doit faire valider la
configuration avant de lancer l'optimisation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from core.models import CVRPInstance
from hpo.search_space import DEFAULT_EVAL_SEEDS, check_algorithm, make_params, params_dict
from optimization.ant_colony import ACOParams
from optimization.genetic_algorithm import GAParams

MANUAL, OPTUNA, KERASTUNER, AGENTS = "Manuel", "Optuna", "KerasTuner", "IA agentique"
MODES = (MANUAL, OPTUNA, KERASTUNER, AGENTS)
_ALIASES = {"manuel": MANUAL, "manual": MANUAL, "optuna": OPTUNA, "kerastuner": KERASTUNER,
            "keras_tuner": KERASTUNER, "keras": KERASTUNER, "ia agentique": AGENTS, "agents": AGENTS,
            "ia": AGENTS, "agentique": AGENTS}


@dataclass
class HPOConfig:
    mode: str
    algorithm: str
    params: GAParams | ACOParams
    summary: str
    requires_human_validation: bool = False
    report: object = None            # HPOResult (Optuna / KerasTuner) ou AgentsSession (IA agentique)
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return params_dict(self.params)


def normalize_mode(mode: str) -> str:
    m = _ALIASES.get(str(mode).strip().lower().replace("-", " "))
    if m is None:
        raise ValueError(f"Mode HPO inconnu : {mode!r} (attendu : {', '.join(MODES)}).")
    return m


def get_config(mode: str, algorithm: str, inst: CVRPInstance | None = None, *,
               manual: dict | GAParams | ACOParams | None = None, seed: int = 42,
               n_trials: int | None = None, eval_seeds=DEFAULT_EVAL_SEEDS,
               space: dict | None = None, fixed: dict | None = None,
               on_trial: Callable | None = None, runner=None, search=None,
               workdir=None, optimizer_hook: Callable | None = None) -> HPOConfig:
    """Renvoie une configuration utilisable par l'AG ou l'ACO, quel que soit le mode.

    manual : paramètres du mode Manuel (dict ou GAParams/ACOParams) ; sert aussi de base aux autres modes
             pour les paramètres non réglés.
    fixed  : paramètres imposés pendant la recherche (ex. {"generations": 100} pour borner le budget).
    optimizer_hook(opt) : reçoit l'optimiseur Optuna/KerasTuner (pour pouvoir appeler opt.stop()).
    """
    mode, algorithm = normalize_mode(mode), check_algorithm(algorithm)
    base = params_dict(manual) if isinstance(manual, (GAParams, ACOParams)) else dict(manual or {})

    if mode == MANUAL:
        p = make_params(algorithm, base, base.get("seed", seed))
        return HPOConfig(mode, algorithm, p, "Paramètres saisis manuellement.")

    if inst is None:
        raise ValueError(f"Le mode {mode} a besoin d'une instance chargée (avec sa matrice de distances).")
    if inst.dist_km is None:
        raise ValueError("L'instance n'a pas de matrice de distances : chargez d'abord les matrices OSRM.")

    if mode in (OPTUNA, KERASTUNER):
        if mode == OPTUNA:
            from hpo.optuna_optimizer import DEFAULT_TRIALS, OptunaOptimizer
            opt = OptunaOptimizer(inst, algorithm, n_trials or DEFAULT_TRIALS, eval_seeds, seed, space, fixed)
        else:
            from hpo.kerastuner_optimizer import DEFAULT_TRIALS, KerasTunerOptimizer
            opt = KerasTunerOptimizer(inst, algorithm, n_trials or DEFAULT_TRIALS, eval_seeds, seed, space,
                                      fixed, workdir=workdir)
        if optimizer_hook:
            optimizer_hook(opt)
        res = opt.run(on_trial)
        if res.best_params is None:
            raise RuntimeError(f"{mode} : aucun trial terminé, aucune configuration à proposer.")
        p = make_params(algorithm, {**base, **res.best_params}, seed)
        return HPOConfig(mode, algorithm, p, res.summary, report=res,
                         details={"importance": res.importance, "history": res.history()})

    from hpo.agents.agents import run_agents
    session = run_agents(inst, algorithm, runner=runner, search=search, space=space)
    p = make_params(algorithm, {**base, **session.final_config, **(fixed or {})}, seed)
    return HPOConfig(mode, algorithm, p, f"Décidé par : {session.decided_by}.\n{session.verdict}",
                     requires_human_validation=True, report=session,
                     details={"decided_by": session.decided_by, "disagreements": session.disagreements,
                              "fallback_reason": session.fallback_reason})
