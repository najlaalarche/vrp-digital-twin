"""Système multi-agents (SDK Google Antigravity) pour régler l'AG ou l'ACO du CVRP.

- Agent Web : appelle lui-même l'outil recherche_web (DuckDuckGo réel) ; ne cite que les sources
  [S#] renvoyées par l'outil (vérifié par Python).
- Agent Scholar : analyse théorique, sans outil.
- Agent Maroc / Données locales : reçoit les caractéristiques de l'instance CALCULÉES en Python
  (hpo/agents/features.py) et recommande.
- Orchestrateur : compare les trois propositions (désaccords aussi calculés par Python) et rend
  un verdict justifié.

Chaque sortie est un JSON validé par Python ; 60 s maximum par agent. Si l'orchestrateur échoue,
une décision de secours Python est prise (combinaison des propositions valides, sinon règles).
La configuration finale doit être validée par un humain avant le run (requires_human_validation).
"""
from __future__ import annotations

import logging
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from dataclasses import asdict, dataclass, field

from core.models import CVRPInstance
from hpo.agents.features import features_text, instance_features, rule_based_config
from hpo.agents.runner import AGENT_TIMEOUT_S, AntigravityRunner, call_agent, model_label
from hpo.agents.schemas import (AgentResult, SchemaError, compare_configs, config_json_schema,
                                orchestrator_json_schema, validate_config, validate_orchestrator,
                                validate_web, web_json_schema)
from hpo.agents.web_search import make_search_tool
from hpo.search_space import GA, check_algorithm, get_space, snap, space_text

log = logging.getLogger(__name__)

WEB, SCHOLAR, MAROC, ORCH = "Agent Web", "Agent Scholar", "Agent Maroc", "Orchestrateur"
FALLBACK = "décision de secours Python"

_ALGO_TXT = {GA: "un algorithme génétique (giant tour + Split de Prins, croisement OX/PMX)",
             "ACO": "une colonie de fourmis (Ant System avec renfort élitiste, retour au dépôt "
                    "quand la capacité restante est insuffisante)"}

WEB_SYSTEM = ("Tu es un chercheur en optimisation combinatoire. Tu disposes d'un outil recherche_web(requete) "
              "qui interroge DuckDuckGo et renvoie des sources numérotées [S1], [S2]… Appelle-le toi-même "
              "(2 à 5 requêtes courtes en anglais), puis propose une configuration en citant EXCLUSIVEMENT "
              "les identifiants renvoyés par l'outil. N'invente aucune source, URL ni auteur.")
SCHOLAR_SYSTEM = ("Tu es un professeur spécialiste des métaheuristiques pour les problèmes de tournées (VRP). "
                  "Tu raisonnes à partir de la théorie (exploration / exploitation, convergence, complexité) "
                  "sans citer de sources externes.")
MAROC_SYSTEM = ("Tu es l'analyste des données locales d'une plateforme logistique à Casablanca (Sidi Maarouf). "
                "Tu reçois des caractéristiques de l'instance calculées par Python : fonde ta recommandation "
                "UNIQUEMENT sur ces chiffres, sans en inventer d'autres.")
ORCH_SYSTEM = ("Tu es l'orchestrateur d'un système multi-agents. Tu compares des propositions de réglage, "
               "listes les désaccords et rends un verdict justifié. Tu ne rajoutes aucune source.")

COMMON = """Problème : CVRP (dépôt unique, flotte de véhicules à capacité), résolu par {algo}.
Objectif : minimiser la distance routière totale (matrice OSRM) avec pénalité de capacité.
Caractéristiques de l'instance (calculées par Python) :
{features}

Domaine autorisé (vérifié par Python, toute valeur hors domaine est rejetée) :
{space}"""

WEB_PROMPT = COMMON + """

Mission : utilise l'outil recherche_web pour trouver des sources sur le réglage de cet algorithme pour le
CVRP / VRP, puis propose UNE configuration. Règles : cite uniquement des identifiants [S#] renvoyés par l'outil,
sous la forme [S1] dans la justification ; aucune URL ; si les sources ne couvrent pas un paramètre, dis-le ;
"cited_sources" contient exactement les identifiants cités. Réponds par un objet JSON avec tous les
paramètres, "justification" (français, 4 à 8 phrases) et "cited_sources"."""

SCHOLAR_PROMPT = COMMON + """

Mission : analyse théorique du réglage de cet algorithme pour CETTE instance, puis propose UNE configuration.
Réponds par un objet JSON avec tous les paramètres et "justification" (français, 4 à 8 phrases)."""

MAROC_PROMPT = COMMON + """

Recommandation de référence des règles Python (heuristique, pas un résultat mesuré) :
{rules}

Mission : en t'appuyant sur les chiffres ci-dessus (taille, taux de remplissage, dispersion géographique,
asymétrie de la matrice), propose UNE configuration. Réponds par un objet JSON avec tous les paramètres et
"justification" (français, 4 à 8 phrases, cite les chiffres utilisés)."""

ORCH_PROMPT = COMMON + """

Propositions des agents :
{proposals}

Désaccords calculés par Python (tolérance 10 % du domaine) :
{diff}

Mission : compare les propositions, liste les désaccords (paramètre, décision, raison) et rends un verdict.
Tu peux reprendre une proposition, en combiner plusieurs ou trancher autrement, toujours dans le domaine.
Réponds par un objet JSON : "final" (tous les paramètres + "justification"), "disagreements",
"verdict" (français, 3 à 6 phrases)."""


@dataclass
class AgentsSession:
    algorithm: str
    features: dict
    agents: dict[str, AgentResult]
    orchestrator: AgentResult | None
    final_config: dict
    decided_by: str                       # "Orchestrateur" ou "décision de secours Python"
    verdict: str
    disagreements: list[dict]             # calculés par Python
    fallback_reason: str = ""
    requires_human_validation: bool = True
    elapsed_s: float = 0.0
    log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _fmt(res: AgentResult) -> str:
    if not res.ok:
        return f"{res.agent} : ÉCHEC ({res.error})"
    ps = ", ".join(f"{k}={v}" for k, v in res.config.items())
    return f"{res.agent} : {ps}\n  justification : {res.justification}"


def _timed(agent: str, runner, fn) -> AgentResult:
    t0 = time.perf_counter()
    try:
        res = fn()
    except Exception as e:  # noqa: BLE001  (délai, JSON invalide, réseau, quota…)
        log.warning("%s : %s", agent, e)
        res = AgentResult(agent, model_label(runner), None, error=f"{type(e).__name__} : {e}")
    res.elapsed_s = round(time.perf_counter() - t0, 2)
    return res


# ------------------------------------------------------------------ agents
def run_web(runner, algorithm, ctx: dict, space, search=None) -> AgentResult:
    tool, hits, calls = make_search_tool(search)

    def validator(data):
        if not hits:
            raise SchemaError("aucune source obtenue par recherche_web : appelle l'outil avant de répondre.")
        return validate_web(algorithm, data, {h.id for h in hits}, space)

    def go():
        (cfg, just, cited), _ = call_agent(runner, WEB_SYSTEM, WEB_PROMPT.format(**ctx),
                                           web_json_schema(algorithm, space), validator, [tool])
        for h in hits:
            h.cited = h.id in cited
        return AgentResult(WEB, model_label(runner), cfg, just, list(hits),
                           extra={"tool_calls": calls, "cited": cited,
                                  "note": f"{len(calls)} recherche(s) DuckDuckGo, {len(hits)} source(s), "
                                          f"{len(cited)} citée(s), vérifiées par Python."})
    res = _timed(WEB, runner, go)
    res.extra.setdefault("tool_calls", calls)
    return res


def run_scholar(runner, algorithm, ctx: dict, space) -> AgentResult:
    def go():
        (cfg, just), _ = call_agent(runner, SCHOLAR_SYSTEM, SCHOLAR_PROMPT.format(**ctx),
                                    config_json_schema(algorithm, space),
                                    lambda d: validate_config(algorithm, d, space))
        return AgentResult(SCHOLAR, model_label(runner), cfg, just)
    return _timed(SCHOLAR, runner, go)


def run_maroc(runner, algorithm, ctx: dict, space, features: dict, rules: dict) -> AgentResult:
    def go():
        (cfg, just), _ = call_agent(runner, MAROC_SYSTEM, MAROC_PROMPT.format(**ctx),
                                    config_json_schema(algorithm, space),
                                    lambda d: validate_config(algorithm, d, space))
        return AgentResult(MAROC, model_label(runner), cfg, just,
                           extra={"features": features, "python_rules": rules})
    res = _timed(MAROC, runner, go)
    res.extra.setdefault("features", features)          # calculées en Python même si le LLM échoue
    res.extra.setdefault("python_rules", rules)
    return res


def run_orchestrator(runner, algorithm, ctx: dict, space, agents: dict[str, AgentResult],
                     diff: list[dict]) -> AgentResult:
    diff_txt = "\n".join(f"- {d['parameter']} : {d['values']} ({'accord' if d['agree'] else 'DÉSACCORD'})"
                         for d in diff) or "(moins de deux propositions valides : non comparable)"
    prompt = ORCH_PROMPT.format(**ctx, proposals="\n".join(_fmt(a) for a in agents.values()), diff=diff_txt)

    def go():
        (cfg, just, dis, verdict), _ = call_agent(runner, ORCH_SYSTEM, prompt,
                                                  orchestrator_json_schema(algorithm, space),
                                                  lambda d: validate_orchestrator(algorithm, d, space))
        return AgentResult(ORCH, model_label(runner), cfg, just,
                           extra={"disagreements": dis, "verdict": verdict})
    return _timed(ORCH, runner, go)


# ------------------------------------------------------- décision de secours
def python_fallback(algorithm: str, space: dict, agents: dict[str, AgentResult],
                    rules: dict) -> tuple[dict, str]:
    """Médiane (numériques) / vote majoritaire (catégoriels) des propositions valides ; règles sinon."""
    valid = [a.config for a in agents.values() if a.ok]
    if not valid:
        return dict(rules), "Aucun agent valide : configuration issue des règles Python (features de l'instance)."
    out = {}
    for k, d in space.items():
        vals = [c[k] for c in valid]
        if d[0] == "cat":
            counts = {v: vals.count(v) for v in vals}
            top = max(counts.values())
            winners = [v for v, c in counts.items() if c == top]
            out[k] = rules[k] if rules.get(k) in winners else winners[0]
        else:
            out[k] = snap(d, statistics.median(vals))
    names = ", ".join(a.agent for a in agents.values() if a.ok)
    return out, (f"Combinaison Python de {len(valid)} proposition(s) valide(s) ({names}) : médiane pour les "
                 "paramètres numériques, vote majoritaire pour les catégoriels (égalité → règle Python).")


# ------------------------------------------------------------------ session
def run_agents(inst: CVRPInstance, algorithm: str, runner=None, search=None, space: dict | None = None,
               timeout_s: float = AGENT_TIMEOUT_S) -> AgentsSession:
    """Lance les 3 agents en parallèle puis l'orchestrateur ; renvoie toujours une configuration."""
    t0 = time.perf_counter()
    algorithm = check_algorithm(algorithm)
    space = get_space(algorithm, space)
    features = instance_features(inst)
    rules, rules_why = rule_based_config(algorithm, features)
    rules = {k: v for k, v in rules.items() if k in space}
    journal = []
    ctx = {"algo": _ALGO_TXT[algorithm], "features": features_text(features),
           "space": space_text(algorithm, space),
           "rules": ", ".join(f"{k}={v}" for k, v in rules.items()) + f"\n{rules_why}"}

    if runner is None:
        try:
            runner = AntigravityRunner(timeout_s=timeout_s)
        except Exception as e:  # noqa: BLE001  (SDK ou clé absents)
            agents = {a: AgentResult(a, "indisponible", None, error=str(e)) for a in (WEB, SCHOLAR, MAROC)}
            agents[MAROC].extra = {"features": features, "python_rules": rules}
            cfg, why = python_fallback(algorithm, space, agents, rules)
            return AgentsSession(algorithm, features, agents, None, cfg, FALLBACK, f"{why}\n{rules_why}", [],
                                 fallback_reason=str(e), elapsed_s=round(time.perf_counter() - t0, 2),
                                 log=[f"Agents indisponibles : {e}"])

    jobs = {WEB: lambda: run_web(runner, algorithm, ctx, space, search),
            SCHOLAR: lambda: run_scholar(runner, algorithm, ctx, space),
            MAROC: lambda: run_maroc(runner, algorithm, ctx, space, features, rules)}
    agents: dict[str, AgentResult] = {}
    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="agent")
    futures = {name: pool.submit(fn) for name, fn in jobs.items()}
    deadline = time.monotonic() + timeout_s + 5          # garde-fou si le SDK ne rend pas la main
    for name, fut in futures.items():
        try:
            agents[name] = fut.result(timeout=max(0.1, deadline - time.monotonic()))
        except FutTimeout:
            agents[name] = AgentResult(name, model_label(runner), None,
                                       error=f"TimeoutError : délai de {timeout_s:.0f} s dépassé")
    pool.shutdown(wait=False, cancel_futures=True)
    for a in agents.values():
        journal.append(f"{a.agent} : {'OK' if a.ok else 'ÉCHEC — ' + str(a.error)} ({a.elapsed_s} s)")

    diff = compare_configs({n: a.config for n, a in agents.items()}, space)
    orch = None
    if any(a.ok for a in agents.values()):
        with ThreadPoolExecutor(max_workers=1) as p1:
            fut = p1.submit(run_orchestrator, runner, algorithm, ctx, space, agents, diff)
            try:
                orch = fut.result(timeout=timeout_s + 5)
            except FutTimeout:
                orch = AgentResult(ORCH, model_label(runner), None,
                                   error=f"TimeoutError : délai de {timeout_s:.0f} s dépassé")
        journal.append(f"{ORCH} : {'OK' if orch.ok else 'ÉCHEC — ' + str(orch.error)} ({orch.elapsed_s} s)")

    if orch is not None and orch.ok:
        return AgentsSession(algorithm, features, agents, orch, orch.config, ORCH, orch.extra["verdict"], diff,
                             elapsed_s=round(time.perf_counter() - t0, 2), log=journal)
    reason = orch.error if orch is not None else "aucun agent n'a produit de proposition valide"
    cfg, why = python_fallback(algorithm, space, agents, rules)
    journal.append(f"{FALLBACK} : {why}")
    return AgentsSession(algorithm, features, agents, orch, cfg, FALLBACK, why, diff, fallback_reason=reason,
                         elapsed_s=round(time.perf_counter() - t0, 2), log=journal)
