"""IA agentique : faux runner Antigravity (AUCUN appel réel à Gemini, aucun réseau)."""
import asyncio
import json
import threading

import pytest

from hpo.agents import agents as ag
from hpo.agents.features import instance_features, rule_based_config
from hpo.agents.runner import Turn
from hpo.agents.schemas import SchemaError, validate_config, validate_web
from hpo.hpo_manager import get_config
from optimization.ant_colony import ACOParams

JUST = "m proche de n et rho modéré équilibrent exploration et exploitation sur cette instance."
GOOD = {"n_ants": 20, "iterations": 100, "alpha": 1.0, "beta": 3.0, "rho": 0.1, "elitist": 1.0,
        "justification": JUST}
WEB_OK = GOOD | {"beta": 2.0, "justification": JUST + " Valeurs usuelles [S1].", "cited_sources": ["S1"]}
SCH_OK = GOOD | {"beta": 5.0, "rho": 0.3}
ORCH_OK = {"final": GOOD | {"beta": 2.5}, "verdict": "Compromis sur beta entre web et scholar, le reste fait consensus.",
           "disagreements": [{"parameter": "beta", "decision": "2.5", "reason": "compromis"}]}
HITS = [{"title": f"ACO paper {i}", "href": f"https://example.org/{i}", "body": "rho beta"} for i in range(3)]


class FakeRunner:
    model = "faux-modele"

    def __init__(self, script):
        self.script, self.calls, self.lock = script, [], threading.Lock()

    def run(self, system, prompts, schema, tools=None):
        name = {ag.WEB_SYSTEM: "web", ag.SCHOLAR_SYSTEM: "sch", ag.MAROC_SYSTEM: "maroc",
                ag.ORCH_SYSTEM: "orch"}[system]
        with self.lock:
            self.calls.append(name)
        plan = self.script[name]
        if plan == "timeout":
            raise asyncio.TimeoutError()
        if plan == "error":
            raise RuntimeError("503 UNAVAILABLE")
        turns, prompt, answers = [], prompts(None), list(plan)
        while prompt is not None and answers:
            if name == "web" and tools:
                tools[0]("ant colony optimization cvrp parameters")
            a = answers.pop(0)
            turns.append(Turn(a if isinstance(a, dict) else None,
                              a if isinstance(a, str) else json.dumps(a), []))
            prompt = prompts(turns)
        return turns


def _run(small, script):
    r = FakeRunner(script)
    return ag.run_agents(small, "ACO", runner=r, search=lambda q, k: HITS), r


def test_four_agents_ok(small):
    s, r = _run(small, {"web": [WEB_OK], "sch": [SCH_OK], "maroc": [GOOD], "orch": [ORCH_OK]})
    assert sorted(r.calls) == ["maroc", "orch", "sch", "web"] and r.calls[-1] == "orch"
    assert s.decided_by == ag.ORCH and s.final_config["beta"] == 2.5 and s.requires_human_validation
    web = s.agents[ag.WEB]
    assert [x.id for x in web.sources if x.cited] == ["S1"] and len(web.sources) == 3
    assert web.extra["tool_calls"][0]["resultats"] == 3
    assert {d["parameter"]: d["agree"] for d in s.disagreements}["beta"] is False
    assert s.agents[ag.MAROC].extra["features"]["n_clients"] == 8


def test_corrective_retry_then_ok(small):
    bad = GOOD | {"rho": 1.5}
    s, _ = _run(small, {"web": [WEB_OK], "sch": [bad, SCH_OK], "maroc": ["```json\n" + json.dumps(GOOD) + "\n```"],
                        "orch": [ORCH_OK]})
    assert s.agents[ag.SCHOLAR].ok and s.agents[ag.MAROC].ok and s.decided_by == ag.ORCH


def test_orchestrator_failure_uses_python_fallback(small):
    s, _ = _run(small, {"web": [WEB_OK], "sch": [SCH_OK], "maroc": "timeout", "orch": "error"})
    assert s.decided_by == ag.FALLBACK and "503" in s.fallback_reason
    assert not s.agents[ag.MAROC].ok and "délai" in s.agents[ag.MAROC].error
    assert s.final_config["beta"] == 3.5 and s.final_config["rho"] == 0.2      # médianes de web et scholar
    assert s.agents[ag.MAROC].extra["features"]                                 # features Python malgré l'échec


def test_all_agents_fail_rules_fallback(small):
    s, r = _run(small, {"web": "error", "sch": "timeout", "maroc": "error", "orch": [ORCH_OK]})
    rules, _ = rule_based_config("ACO", instance_features(small))
    assert "orch" not in r.calls and s.decided_by == ag.FALLBACK and s.final_config == rules


def test_web_agent_rejects_invented_sources(small):
    fake = WEB_OK | {"justification": JUST + " Voir [S9].", "cited_sources": ["S9"]}
    s, _ = _run(small, {"web": [fake, fake], "sch": [SCH_OK], "maroc": [GOOD], "orch": [ORCH_OK]})
    assert not s.agents[ag.WEB].ok and "inexistantes" in s.agents[ag.WEB].error
    with pytest.raises(SchemaError):
        validate_web("ACO", WEB_OK | {"cited_sources": []}, {"S1"})


def test_validation_is_strict():
    with pytest.raises(SchemaError):
        validate_config("AG", {"population": 50})
    with pytest.raises(SchemaError):
        validate_config("ACO", GOOD | {"n_ants": 20.5})


def test_features_computed_in_python(small):
    f = instance_features(small)
    assert f["n_clients"] == 8 and f["n_vehicules"] == 3 and f["demande_totale"] == 24
    assert f["taux_remplissage"] == 0.8 and f["dist_depot_moyenne_km"] > 0 and f["asymetrie_moyenne"] > 0


def test_get_config_agents_mode(small):
    r = FakeRunner({"web": [WEB_OK], "sch": [SCH_OK], "maroc": [GOOD], "orch": [ORCH_OK]})
    cfg = get_config("IA agentique", "ACO", small, runner=r, search=lambda q, k: HITS, seed=9)
    assert isinstance(cfg.params, ACOParams) and cfg.params.beta == 2.5 and cfg.params.seed == 9
    assert cfg.requires_human_validation


def test_get_config_agents_without_sdk_or_key(small, monkeypatch):
    monkeypatch.setattr(ag, "AntigravityRunner", lambda **k: (_ for _ in ()).throw(RuntimeError("clé absente")))
    cfg = get_config("agents", "AG", small)
    assert cfg.details["decided_by"] == ag.FALLBACK and "clé absente" in cfg.details["fallback_reason"]
