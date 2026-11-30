"""Mode « Full agentic » : un agent pilote (SDK Google Antigravity) choisit lui-même l'algorithme
(AG ou ACO) et ses réglages en appelant des OUTILS Python, puis propose une configuration finale
justifiée, soumise à UNE validation humaine avant le run final à budget complet.

Outils (appelés par l'agent) :
  get_instance_features()                  caractéristiques calculées par Python (Agent Maroc)
  run_pilot(algorithm, params, seeds)      petit run AG / ACO à budget réduit (vrai calcul)
  run_optuna(algorithm, n_trials)          petite recherche Optuna (5 trials max, budget réduit)
  consult_hpo_agents(algorithm)            3 agents + orchestrateur existants (hpo/agents/agents.py)

Garde-fous Python :
  - budget : MAX_TOOL_CALLS appels d'outils et MAX_SECONDS au total (configurables) ; au-delà, les
    outils refusent et demandent de conclure ; délai dur = MAX_SECONDS + marge de conclusion ;
  - paramètres validés par Python (domaine SPACES + make_params) avant chaque run ;
  - chiffres de la justification comparés aux résultats des outils (non retrouvés → signalés) ;
  - échec de Gemini / SDK / JSON : décision de secours Python (pilote AG et ACO par défaut, garde le
    meilleur, 5 trials Optuna), affichée « Décision de secours Python ».
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from dataclasses import asdict, dataclass, field
from typing import Callable

from core.models import CVRPInstance
from hpo.agents.features import features_text, instance_features, rule_based_config
from hpo.agents.runner import AntigravityRunner, call_agent, model_label
from hpo.agents.schemas import SchemaError
from hpo.search_space import (ACO, ALGORITHMS, GA, SPACES, Stopped, check_algorithm, evaluate,
                              make_params, params_dict, space_text)
from optimization.ant_colony import ACOParams
from optimization.genetic_algorithm import GAParams
from optimization.operators import RunControl

PILOT = "Agent pilote"
FALLBACK = "Décision de secours Python"
MAX_TOOL_CALLS = 8
MAX_SECONDS = 180.0
CONCLUDE_GRACE_S = 45.0          # temps laissé à l'agent pour rédiger sa conclusion après le budget
MAX_OPTUNA_TRIALS = 5
MAX_SEEDS = 3
DEFAULT_SEEDS = (11, 23)
# budget réduit des essais pilotes (plafonds imposés par Python)
PILOT_CAPS = {GA: {"generations": 60, "population": 40}, ACO: {"iterations": 30, "n_ants": 15}}

SYSTEM = ("Tu es l'agent pilote d'une plateforme d'optimisation de tournées (CVRP) à Casablanca. Tu décides "
          "toi-même quel algorithme utiliser (AG ou ACO) et avec quels réglages, en appelant des outils Python "
          "qui lancent de VRAIS calculs. Tu ne cites aucun chiffre qui ne vient pas d'un résultat d'outil. "
          "Tu respectes strictement le budget d'appels d'outils.")

PROMPT = """Problème : CVRP (dépôt unique, flotte à capacité). Objectif : minimiser la distance routière totale
(matrice OSRM, km) avec pénalité de capacité identique pour les deux algorithmes.
Instance : {name}.

Algorithmes disponibles et domaines autorisés (vérifiés par Python, toute valeur hors domaine est refusée) :
AG (algorithme génétique, giant tour + Split de Prins) :
{space_ga}
ACO (colonie de fourmis, Ant System + renfort élitiste) :
{space_aco}

Outils (chaque outil prend un argument "raison" : une phrase courte expliquant pourquoi tu l'appelles) :
- get_instance_features : caractéristiques de l'instance calculées par Python.
- run_pilot(algorithm, params, seeds) : essai réel à budget RÉDUIT (AG : générations ≤ {cap_ga_g}, population ≤ {cap_ga_p} ;
  ACO : itérations ≤ {cap_aco_i}, fourmis ≤ {cap_aco_m} ; plafonds appliqués par Python). params = objet JSON (texte)
  avec les paramètres à fixer (les autres prennent la valeur par défaut) ; seeds = graines séparées par des virgules
  (1 à {max_seeds}).
- run_optuna(algorithm, n_trials) : petite recherche Optuna (≤ {max_optuna} trials, budget réduit, 2 graines).
- consult_hpo_agents(algorithm) : avis de 3 agents (Web, Scholar, Maroc) + orchestrateur (≈ 30-60 s).

Budget : {max_calls} appels d'outils AU TOTAL et {max_s:.0f} s. Au-delà, les outils refusent : conclus.

Démarche attendue :
1. analyser l'instance (get_instance_features) ;
2. essayer AG ET ACO en pilote (run_pilot), mêmes graines ;
3. comparer les distances moyennes ;
4. affiner les réglages de l'algorithme retenu (run_optuna et/ou consult_hpo_agents et/ou run_pilot) ;
5. conclure.

Réponse finale : un objet JSON avec
- "algorithm" : "AG" ou "ACO" ;
- "params" : TOUS les paramètres de l'algorithme retenu (dans le domaine ci-dessus). generations / iterations
  et population / n_ants sont ceux du RUN FINAL à budget complet (au moins ceux des essais pilotes) ;
- "why_algorithm" : pourquoi cet algorithme (2-4 phrases, chiffres des essais) ;
- "why_params" : pourquoi ces réglages (2-4 phrases, chiffres des essais) ;
- "justification" : synthèse (3-6 phrases). Tous les chiffres cités doivent venir des résultats des outils."""


# ------------------------------------------------------------------ résultats
@dataclass
class PilotTrial:
    n: int
    source: str                 # run_pilot | optuna | secours
    algorithm: str
    params: dict
    seeds: list[int]
    distance_km: float          # moyenne sur les graines
    objective: float
    std: float
    feasible: bool
    time_s: float               # temps de calcul moyen par graine


@dataclass
class PilotSession:
    instance: str
    algorithm: str
    params: dict
    decided_by: str
    why_algorithm: str
    why_params: str
    justification: str
    trials: list[PilotTrial]
    steps: list[dict]
    tool_calls: int
    elapsed_s: float
    features: dict
    model: str = ""
    unverified_numbers: list[str] = field(default_factory=list)
    filled_from_trials: list[str] = field(default_factory=list)
    fallback_reason: str = ""
    stopped: bool = False
    budget: dict = field(default_factory=dict)
    requires_human_validation: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def as_params(self, seed: int = 42):
        return make_params(self.algorithm, self.params, seed)


class PilotStopped(RuntimeError):
    pass


# ------------------------------------------------------------------ validation Python
def validate_values(algorithm: str, values: dict, strict_all: bool = False) -> dict:
    """Paramètres fournis par l'agent : clés connues, types et domaine (aucune correction silencieuse)."""
    algorithm = check_algorithm(algorithm)
    sp = SPACES[algorithm]
    if not isinstance(values, dict):
        raise SchemaError("params doit être un objet JSON.")
    unknown = [k for k in values if k not in sp]
    errors = [f"paramètre inconnu {k!r} pour {algorithm}" for k in unknown]
    if strict_all:
        errors += [f"paramètre manquant {k!r}" for k in sp if k not in values]
    out = {}
    for k, v in values.items():
        if k not in sp:
            continue
        d = sp[k]
        if d[0] == "cat":
            if v in d[1]:
                out[k] = v
            else:
                errors.append(f"{k}={v!r} (attendu {list(d[1])})")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not d[1] <= v <= d[2]:
            errors.append(f"{k}={v!r} (attendu entre {d[1]} et {d[2]})")
        elif d[0] == "int" and int(v) != v:
            errors.append(f"{k}={v!r} (entier attendu)")
        else:
            out[k] = int(v) if d[0] == "int" else round(float(v), 4)
    if errors:
        raise SchemaError("Paramètres refusés par Python : " + " ; ".join(errors))
    make_params(algorithm, out)          # validation des dataclasses (lève ValueError)
    return out


def _defaults(algorithm: str) -> dict:
    p = GAParams() if algorithm == GA else ACOParams()
    return {k: v for k, v in params_dict(p).items() if k in SPACES[algorithm]}


def _pilot_values(algorithm: str, values: dict) -> tuple[dict, list[str]]:
    """Défauts + valeurs de l'agent, puis plafonds du budget pilote (signalés)."""
    v = {**_defaults(algorithm), **values}
    capped = []
    for k, cap in PILOT_CAPS[algorithm].items():
        if v[k] > cap:
            capped.append(f"{k} {v[k]} → {cap}")
            v[k] = cap
    if algorithm == GA and v["elitism"] >= v["population"]:
        v["elitism"] = max(0, v["population"] - 1)
    return v, capped


# ------------------------------------------------------------------ vérification des chiffres
_NUM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(%?)")


def _collect(obj, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, out)


def unverified_numbers(texts: list[str], known: list[float]) -> list[str]:
    """Chiffres « significatifs » (décimaux ou ≥ 10) absents des résultats des outils."""
    bad = []
    for t in texts:
        for m in _NUM.finditer(t or ""):
            raw, pct = m.group(1), m.group(2)
            x = float(raw.replace(",", "."))
            if "." not in raw and "," not in raw and x < 10:
                continue                        # petits entiers (nombre d'essais, de graines…)
            cands = [x] + ([x / 100.0] if pct or x <= 100 else [])
            ok = False
            for v in known:
                for c in cands:
                    tol = max(0.051, 0.006 * abs(v)) if c == x else 0.0051
                    if abs(c - v) <= tol or abs(c - round(v)) < 1e-9 and "." not in raw:
                        ok = True
                        break
                if ok:
                    break
            if not ok and raw + pct not in bad:
                bad.append(raw + pct)
    return bad


# ------------------------------------------------------------------ outils
class PilotTools:
    def __init__(self, inst: CVRPInstance, control: RunControl, on_step: Callable[[dict], None] | None,
                 max_calls: int, max_s: float, t0: float, consult_fn=None):
        self.inst, self.control, self.on_step = inst, control, on_step
        self.max_calls, self.max_s, self.t0 = max_calls, max_s, t0
        self.calls = 0
        self.trials: list[PilotTrial] = []
        self.steps: list[dict] = []
        self.known: list[float] = []
        self.features = instance_features(inst)
        self.consult_fn = consult_fn
        self.lock = threading.Lock()
        _collect(self.features, self.known)
        for a in ALGORITHMS:
            _collect(PILOT_CAPS[a], self.known)

    # -- journal
    def step(self, kind: str, text: str, **extra) -> None:
        s = {"t_s": round(time.perf_counter() - self.t0, 1), "kind": kind, "text": text, **extra}
        self.steps.append(s)
        if self.on_step:
            self.on_step(s)

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def _guard(self, name: str, raison: str, args: dict):
        if self.control.stopped:
            return {"erreur": "arrêt demandé par l'utilisateur : termine immédiatement."}
        if self.calls >= self.max_calls:
            self.step("refus", f"{name} refusé : budget de {self.max_calls} appels d'outils épuisé.")
            return {"erreur": f"budget de {self.max_calls} appels d'outils épuisé : conclus maintenant."}
        if self.elapsed() >= self.max_s:
            self.step("refus", f"{name} refusé : budget de {self.max_s:.0f} s épuisé.")
            return {"erreur": f"budget de temps ({self.max_s:.0f} s) épuisé : conclus maintenant."}
        self.calls += 1
        self.step("outil", f"[{self.calls}/{self.max_calls}] {name}", raison=str(raison or "")[:300], args=args)
        return None

    def _result(self, name: str, res: dict) -> str:
        _collect(res, self.known)
        self.step("résultat", f"{name} → {_short(res)}", result=res)
        return json.dumps(res, ensure_ascii=False)

    def _trial(self, source: str, algorithm: str, rec) -> PilotTrial:
        t = PilotTrial(len(self.trials) + 1, source, algorithm, dict(rec.params), list(rec.seeds),
                       round(rec.distance_km, 3), round(rec.objective, 3), round(rec.std, 3),
                       all(rec.feasible), round(rec.time_s, 3))
        self.trials.append(t)
        return t

    # -- outils exposés à l'agent (docstrings lues par le SDK)
    def tools(self) -> list[Callable]:
        def get_instance_features(raison: str) -> str:
            """Caractéristiques de l'instance calculées par Python : nombre de clients N, véhicules K, demandes,
            taux de remplissage, dispersion géographique, asymétrie de la matrice.

            Args:
                raison: une phrase courte expliquant pourquoi tu appelles cet outil.
            """
            with self.lock:
                g = self._guard("get_instance_features", raison, {})
                if g:
                    return json.dumps(g, ensure_ascii=False)
                return self._result("get_instance_features", dict(self.features))

        def run_pilot(algorithm: str, params: str, seeds: str, raison: str) -> str:
            """Essai réel à budget réduit de l'AG ou de l'ACO sur l'instance. Renvoie distance moyenne (km), durée,
            validité (capacités respectées) et temps de calcul, pour chaque graine et en moyenne.

            Args:
                algorithm: "AG" ou "ACO".
                params: objet JSON (texte) des paramètres à fixer, par exemple {"beta": 3.0}; les autres prennent la valeur par défaut.
                seeds: graines séparées par des virgules, par exemple "11,23" (1 à 3 graines).
                raison: une phrase courte expliquant pourquoi tu appelles cet outil.
            """
            with self.lock:
                g = self._guard("run_pilot", raison, {"algorithm": algorithm, "params": params, "seeds": seeds})
                if g:
                    return json.dumps(g, ensure_ascii=False)
                try:
                    algo = check_algorithm(algorithm)
                    vals = dict(params) if isinstance(params, dict) else json.loads(params or "{}")
                    # budget des essais pilotes : toute valeur entière ≥ 1 (plafonnée ensuite), hors domaine du run final
                    budget = {}
                    for k in PILOT_CAPS[algo]:
                        if k in vals:
                            v = vals.pop(k)
                            if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or v < 1:
                                raise ValueError(f"{k}={v!r} (entier ≥ 1 attendu)")
                            budget[k] = int(v)
                    vals = {**validate_values(algo, vals), **budget}
                    sd = [int(s) for s in re.findall(r"\d+", str(seeds))][:MAX_SEEDS] or list(DEFAULT_SEEDS)
                    values, capped = _pilot_values(algo, vals)
                    make_params(algo, values)
                except (ValueError, SchemaError, json.JSONDecodeError) as e:
                    return self._result("run_pilot", {"erreur": f"paramètres refusés par Python : {e}"})
                try:
                    rec = evaluate(self.inst, algo, values, sd, len(self.trials) + 1, self.control)
                except Stopped:
                    return self._result("run_pilot", {"erreur": "arrêt demandé par l'utilisateur."})
                t = self._trial("run_pilot", algo, rec)
                res = {"essai": t.n, "algorithm": algo, "params_utilises": values, "plafonds_budget_pilote": capped,
                       "graines": sd, "distances_km": [round(x, 3) for x in rec.distances_km],
                       "distance_moyenne_km": t.distance_km, "objectif_moyen": t.objective,
                       "ecart_type": t.std, "toutes_valides": t.feasible,
                       "temps_calcul_moyen_s": t.time_s}
                # durée OSRM de la meilleure solution n'est pas recalculée ici : distance = critère commun
                return self._result("run_pilot", res)

        def run_optuna(algorithm: str, n_trials: int, raison: str) -> str:
            """Petite recherche Optuna (TPE) à budget réduit sur l'algorithme choisi (5 trials maximum, 2 graines par
            trial). Renvoie les trials et la meilleure configuration trouvée.

            Args:
                algorithm: "AG" ou "ACO".
                n_trials: nombre de trials (1 à 5).
                raison: une phrase courte expliquant pourquoi tu appelles cet outil.
            """
            with self.lock:
                g = self._guard("run_optuna", raison, {"algorithm": algorithm, "n_trials": n_trials})
                if g:
                    return json.dumps(g, ensure_ascii=False)
                try:
                    algo = check_algorithm(algorithm)
                    n = int(n_trials)
                    if not 1 <= n <= MAX_OPTUNA_TRIALS:
                        raise ValueError(f"n_trials doit être entre 1 et {MAX_OPTUNA_TRIALS}")
                except (ValueError, TypeError) as e:
                    return self._result("run_optuna", {"erreur": f"refusé par Python : {e}"})
                return self._result("run_optuna", self.optuna(algo, n))

        def consult_hpo_agents(algorithm: str, raison: str) -> str:
            """Consulte les 3 agents existants (Agent Web avec recherche DuckDuckGo, Agent Scholar, Agent Maroc) et
            l'orchestrateur, et renvoie leur configuration recommandée et leur verdict (sans lancer de calcul).

            Args:
                algorithm: "AG" ou "ACO".
                raison: une phrase courte expliquant pourquoi tu appelles cet outil.
            """
            with self.lock:
                g = self._guard("consult_hpo_agents", raison, {"algorithm": algorithm})
                if g:
                    return json.dumps(g, ensure_ascii=False)
                try:
                    algo = check_algorithm(algorithm)
                except ValueError as e:
                    return self._result("consult_hpo_agents", {"erreur": str(e)})
                remaining = max(20.0, self.max_s - self.elapsed())
                return self._result("consult_hpo_agents", self.consult(algo, remaining))

        return [get_instance_features, run_pilot, run_optuna, consult_hpo_agents]

    # -- implémentations réutilisées par la décision de secours
    def optuna(self, algo: str, n: int) -> dict:
        from hpo.optuna_optimizer import OptunaOptimizer
        fixed = dict(PILOT_CAPS[algo])
        space = {k: v for k, v in SPACES[algo].items() if k not in fixed}
        opt = OptunaOptimizer(self.inst, algo, n, DEFAULT_SEEDS, 42, space, fixed)
        opt.control = self.control
        res = opt.run()
        rows = []
        for r in res.records:
            t = self._trial("optuna", algo, r)
            rows.append({"essai": t.n, "params": r.params, "distance_moyenne_km": t.distance_km,
                         "objectif_moyen": t.objective, "toutes_valides": t.feasible})
        if not res.records:
            return {"erreur": "aucun trial Optuna terminé" + (" (arrêt demandé)" if self.control.stopped else "")}
        best = min(rows, key=lambda r: r["objectif_moyen"])
        return {"algorithm": algo, "budget_fixe": fixed, "graines": list(DEFAULT_SEEDS), "trials": rows,
                "meilleur": best}

    def consult(self, algo: str, timeout_s: float) -> dict:
        from hpo.agents.agents import run_agents
        fn = self.consult_fn or (lambda a: run_agents(self.inst, a))
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="consult")   # hors boucle asyncio du pilote
        fut = pool.submit(fn, algo)
        try:
            s = fut.result(timeout=timeout_s)
        except FutTimeout:
            return {"erreur": f"agents trop lents (> {timeout_s:.0f} s) : ignorés."}
        except Exception as e:  # noqa: BLE001
            return {"erreur": f"agents indisponibles : {e}"}
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return {"algorithm": algo, "decide_par": s.decided_by, "config_recommandee": s.final_config,
                "verdict": s.verdict[:800],
                "agents": {k: ("OK" if a.ok else f"échec : {a.error}") for k, a in s.agents.items()}}


def _short(res: dict) -> str:
    if "erreur" in res:
        return "ERREUR : " + str(res["erreur"])
    if "distance_moyenne_km" in res and "essai" in res:
        return (f"essai {res['essai']} {res['algorithm']} : {res['distance_moyenne_km']:.2f} km en moyenne "
                f"(σ {res['ecart_type']:.2f}), valide={res['toutes_valides']}, {res['temps_calcul_moyen_s']:.2f} s/graine"
                + (f", plafonné : {', '.join(res['plafonds_budget_pilote'])}" if res["plafonds_budget_pilote"] else ""))
    if "meilleur" in res:
        b = res["meilleur"]
        return f"{len(res['trials'])} trials Optuna {res['algorithm']}, meilleur {b['distance_moyenne_km']:.2f} km"
    if "config_recommandee" in res:
        return f"{res['decide_par']} : {res['config_recommandee']}"
    if "n_clients" in res:
        return (f"N={res['n_clients']}, K={res['n_vehicules']}, remplissage {res['taux_remplissage']:.0%}")
    return str(res)[:200]


# ------------------------------------------------------------------ réponse finale
def final_schema() -> dict:
    props = {}
    for a in ALGORITHMS:
        for k, d in SPACES[a].items():
            props[k] = ({"type": "string", "enum": list(d[1])} if d[0] == "cat"
                        else {"type": "integer" if d[0] == "int" else "number"})
    return {"type": "object", "properties": {
        "algorithm": {"type": "string", "enum": list(ALGORITHMS)},
        "params": {"type": "object", "properties": props},
        "why_algorithm": {"type": "string"}, "why_params": {"type": "string"},
        "justification": {"type": "string"}},
        "required": ["algorithm", "params", "why_algorithm", "why_params", "justification"]}


def validate_final(data, tools: PilotTools) -> dict:
    if not isinstance(data, dict):
        raise SchemaError("Réponse finale absente ou mal formée.")
    try:
        algo = check_algorithm(data.get("algorithm", ""))
    except ValueError as e:
        raise SchemaError(str(e)) from e
    if not any(t.algorithm == algo for t in tools.trials) and not tools.control.stopped:
        raise SchemaError(f"aucun essai {algo} n'a été réalisé : appelle run_pilot avant de conclure "
                          "(si le budget est épuisé, choisis un algorithme réellement essayé).")
    raw = {k: v for k, v in (data.get("params") or {}).items() if k in SPACES[algo]}
    params = validate_values(algo, raw)
    filled = []
    best = min((t for t in tools.trials if t.algorithm == algo), key=lambda t: t.objective, default=None)
    for k in SPACES[algo]:
        if k not in params:
            params[k] = best.params[k] if best and k in best.params else _defaults(algo)[k]
            filled.append(k)
    for k in ("why_algorithm", "why_params", "justification"):
        if not isinstance(data.get(k), str) or len(data[k].strip()) < 15:
            raise SchemaError(f"champ {k!r} absent ou trop court")
    return {"algorithm": algo, "params": params, "filled": filled,
            **{k: data[k].strip() for k in ("why_algorithm", "why_params", "justification")}}


# ------------------------------------------------------------------ décision de secours
def python_fallback(tools: PilotTools, reason: str) -> dict:
    tools.step("secours", f"{FALLBACK} : {reason}")
    feats = tools.features
    res = {}
    for algo in ALGORITHMS:
        if tools.control.stopped:
            raise PilotStopped()
        values, _ = _pilot_values(algo, {})
        try:
            rec = evaluate(tools.inst, algo, values, list(DEFAULT_SEEDS), len(tools.trials) + 1, tools.control)
        except Stopped:
            raise PilotStopped() from None
        t = tools._trial("secours", algo, rec)
        res[algo] = t
        tools.step("secours", f"pilote {algo} par défaut : {t.distance_km:.2f} km (objectif {t.objective:.2f})")
    algo = min(res, key=lambda a: res[a].objective)
    other = ACO if algo == GA else GA
    opt = tools.optuna(algo, MAX_OPTUNA_TRIALS)
    if tools.control.stopped:
        raise PilotStopped()
    tuned = dict(res[algo].params)
    note = "Optuna indisponible : réglages par défaut conservés."
    if "meilleur" in opt and opt["meilleur"]["objectif_moyen"] < res[algo].objective:
        tuned.update(opt["meilleur"]["params"])
        note = (f"Optuna ({MAX_OPTUNA_TRIALS} trials) : meilleur {opt['meilleur']['distance_moyenne_km']:.2f} km "
                f"< {res[algo].distance_km:.2f} km avec les réglages par défaut : réglages Optuna retenus.")
    elif "meilleur" in opt:
        note = (f"Optuna ({MAX_OPTUNA_TRIALS} trials) : meilleur {opt['meilleur']['distance_moyenne_km']:.2f} km, "
                f"pas mieux que les réglages par défaut ({res[algo].distance_km:.2f} km) : défauts conservés.")
    rules, _ = rule_based_config(algo, feats)        # budget complet du run final (≈ 4n itérations)
    for k in PILOT_CAPS[algo]:
        tuned[k] = max(tuned[k], rules[k])
    tools.step("secours", f"retenu : {algo} — {note}")
    return {"algorithm": algo, "params": validate_values(algo, {k: tuned[k] for k in SPACES[algo]}),
            "filled": [],
            "why_algorithm": (f"Essais pilotes à réglages par défaut (graines {list(DEFAULT_SEEDS)}) : {algo} "
                              f"{res[algo].distance_km:.2f} km contre {other} {res[other].distance_km:.2f} km."),
            "why_params": note + " Budget du run final (générations/itérations, population/fourmis) porté aux "
                                 "règles Python (≈ 4n itérations, ≈ n à 2n individus).",
            "justification": f"{FALLBACK} ({reason}). Meilleur algorithme mesuré puis réglé par Optuna."}


# ------------------------------------------------------------------ session
def run_pilot_session(inst: CVRPInstance, on_step: Callable[[dict], None] | None = None,
                      control: RunControl | None = None, runner=None,
                      max_tool_calls: int = MAX_TOOL_CALLS, max_seconds: float = MAX_SECONDS,
                      consult_fn=None) -> PilotSession:
    """Session Full agentic complète ; renvoie toujours une configuration (agent ou secours Python),
    sauf arrêt utilisateur (PilotStopped)."""
    t0 = time.perf_counter()
    control = control or RunControl()
    tools = PilotTools(inst, control, on_step, max_tool_calls, max_seconds, t0, consult_fn)
    tools.step("début", f"Session Full agentic sur {inst.name} : budget {max_tool_calls} appels d'outils, "
                        f"{max_seconds:.0f} s.")
    decided, reason, final, model = PILOT, "", None, "—"
    try:
        if runner is None:
            runner = AntigravityRunner(timeout_s=max_seconds + CONCLUDE_GRACE_S)
        model = model_label(runner)
        tools.step("agent", f"{PILOT} démarré ({model}).")
        prompt = PROMPT.format(name=inst.name, space_ga=space_text(GA), space_aco=space_text(ACO),
                               cap_ga_g=PILOT_CAPS[GA]["generations"], cap_ga_p=PILOT_CAPS[GA]["population"],
                               cap_aco_i=PILOT_CAPS[ACO]["iterations"], cap_aco_m=PILOT_CAPS[ACO]["n_ants"],
                               max_seeds=MAX_SEEDS, max_optuna=MAX_OPTUNA_TRIALS, max_calls=max_tool_calls,
                               max_s=max_seconds)
        final, call = call_agent(runner, SYSTEM, prompt, final_schema(), lambda d: validate_final(d, tools),
                                 tools.tools())
        for e in call.errors:
            tools.step("correction", f"Réponse refusée par Python, relance corrective : {e}")
    except Exception as e:  # noqa: BLE001  (SDK, clé, quota, délai, JSON invalide)
        if control.stopped:
            raise PilotStopped() from None
        reason = f"{type(e).__name__} : {e}"
        if isinstance(e, TimeoutError) or "Timeout" in type(e).__name__:
            reason = f"délai dépassé ({max_seconds + CONCLUDE_GRACE_S:.0f} s)"
        decided = FALLBACK
    if control.stopped:
        raise PilotStopped()
    if final is None:
        final = python_fallback(tools, reason)
    texts = [final["why_algorithm"], final["why_params"], final["justification"]]
    known = list(tools.known)
    _collect(final["params"], known)
    _collect(list(DEFAULT_SEEDS), known)
    known += [float(max_tool_calls), float(max_seconds), float(MAX_OPTUNA_TRIALS), float(len(tools.trials))]
    for a in tools.trials:                       # écarts entre essais (km et %), dérivés des résultats
        for b in tools.trials:
            if a is not b and b.distance_km > 0:
                known += [abs(a.distance_km - b.distance_km),
                          100.0 * abs(a.distance_km - b.distance_km) / b.distance_km]
    bad = unverified_numbers(texts, known) if decided == PILOT else []
    if bad:
        tools.step("vérification", "Chiffres NON retrouvés dans les résultats des outils : " + ", ".join(bad))
    elif decided == PILOT:
        tools.step("vérification", "Tous les chiffres significatifs de la justification proviennent des outils.")
    if final["filled"]:
        tools.step("vérification", "Paramètres absents de la réponse, repris du meilleur essai : "
                                   + ", ".join(final["filled"]))
    tools.step("fin", f"Décidé par : {decided} — {final['algorithm']} {final['params']}")
    return PilotSession(inst.name, final["algorithm"], final["params"], decided, final["why_algorithm"],
                        final["why_params"], final["justification"], list(tools.trials), list(tools.steps),
                        tools.calls, round(time.perf_counter() - t0, 1), tools.features, model,
                        unverified_numbers=bad, filled_from_trials=final["filled"], fallback_reason=reason,
                        budget={"max_tool_calls": max_tool_calls, "max_seconds": max_seconds,
                                "pilot_caps": PILOT_CAPS, "max_optuna_trials": MAX_OPTUNA_TRIALS})


__all__ = ["run_pilot_session", "PilotSession", "PilotStopped", "PILOT", "FALLBACK", "MAX_TOOL_CALLS",
           "MAX_SECONDS", "features_text"]
