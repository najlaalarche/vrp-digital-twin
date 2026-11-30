"""Exécution d'un agent via le SDK officiel Google Antigravity (repris de TSP_40).

Agent + LocalAgentConfig, aucun outil intégré (fichiers, commandes) : uniquement nos outils Python.
Sortie structurée (response_schema), validée par Python, une relance corrective dans la même
session, 60 s maximum par agent. La clé GEMINI_API_KEY est lue dans .env, jamais journalisée.
Les tests injectent un faux runner : aucun appel réel à Gemini.
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Callable

from hpo.agents.schemas import SchemaError, extract_json

SDK_LABEL = "Antigravity SDK"
AGENT_TIMEOUT_S = 60
DEFAULT_MODEL = "gemini-3.5-flash-lite"     # dernier modèle ayant répondu dans TSP_40


class AgentsUnavailable(RuntimeError):
    pass


def sdk_available() -> bool:
    try:
        import google.antigravity  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def load_api_key() -> str:
    import config.settings  # noqa: F401  (charge .env)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise AgentsUnavailable("Clé GEMINI_API_KEY absente : ajoutez-la dans le fichier .env du projet.")
    return key


@dataclass
class Turn:
    data: dict | None          # sortie structurée si fournie par le SDK
    text: str
    tool_calls: list[dict]     # [{"name", "args"}]


class AntigravityRunner:
    """Une session Antigravity par agent : prompt, relances correctives éventuelles, délai global."""

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout_s: float = AGENT_TIMEOUT_S):
        if not sdk_available():
            raise AgentsUnavailable("SDK google-antigravity absent (pip install google-antigravity).")
        self.model = model or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
        self._key = api_key or load_api_key()
        self.timeout_s = timeout_s

    def run(self, system: str, prompts: Callable, schema: dict,
            tools: list[Callable] | None = None) -> list[Turn]:
        return asyncio.run(asyncio.wait_for(self._session(system, prompts, schema, tools or []),
                                            self.timeout_s))

    async def _session(self, system, prompts, schema, tools) -> list[Turn]:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
        cfg = LocalAgentConfig(
            model=self.model, api_key=self._key, system_instructions=system, tools=tools,
            capabilities=CapabilitiesConfig(enabled_tools=[], enable_subagents=False),
            response_schema=schema)
        turns: list[Turn] = []
        async with Agent(cfg) as agent:
            prompt = prompts(None)
            while prompt is not None:
                resp = await agent.chat(prompt)
                calls = [{"name": str(c.name), "args": dict(c.args)} async for c in resp.tool_calls]
                data = await resp.structured_output()
                text = await resp.text()
                if data is not None and not isinstance(data, dict):
                    try:
                        data = json.loads(data) if isinstance(data, str) else dict(data)
                    except (TypeError, ValueError):
                        data = None
                turns.append(Turn(data, text, calls))
                prompt = prompts(turns)
        return turns


@dataclass
class AgentCall:
    """Valide la dernière réponse ; si invalide, renvoie un prompt correctif (une seule fois)."""
    validator: Callable
    first_prompt: str
    retries: int = 1
    turns: list[Turn] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    value: object = None

    def next_prompt(self, turns):
        if turns is None:
            return self.first_prompt
        last = turns[-1]
        try:
            payload = last.data if last.data is not None else extract_json(last.text)
            self.value = self.validator(payload)
            return None
        except SchemaError as e:
            self.errors.append(str(e))
            if len(self.errors) > self.retries:
                return None
            return (f"Ta réponse précédente est invalide : {e}\n"
                    "Corrige-la et renvoie UNIQUEMENT l'objet JSON demandé.")


def call_agent(runner, system: str, prompt: str, schema: dict, validator: Callable,
               tools: list[Callable] | None = None):
    """Renvoie (valeur validée, AgentCall). Lève TimeoutError ou SchemaError."""
    call = AgentCall(validator, prompt)
    try:
        call.turns = runner.run(system, call.next_prompt, schema, tools)
    except asyncio.TimeoutError:
        raise TimeoutError(f"délai de {AGENT_TIMEOUT_S} s dépassé") from None
    if call.value is None:
        raise SchemaError("Réponse JSON invalide : " + " | ".join(call.errors or ["aucune réponse"]))
    return call.value, call


def model_label(runner) -> str:
    return f"{SDK_LABEL} · {getattr(runner, 'model', '?')}"
