"""Schémas JSON des agents et validation Python stricte (aucune correction silencieuse)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from hpo.search_space import get_space


class SchemaError(ValueError):
    pass


def extract_json(text: str) -> dict:
    """Premier objet JSON d'un texte (réponse brute ou bloc ```json)."""
    if not text:
        raise SchemaError("Réponse vide.")
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = m.group(1) if m else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise SchemaError("Aucun objet JSON trouvé dans la réponse.")
        candidate = text[start:end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise SchemaError(f"JSON invalide : {e}") from e
    if not isinstance(data, dict):
        raise SchemaError("Le JSON doit être un objet.")
    return data


# ------------------------------------------------------------------ schémas
def config_json_schema(algorithm: str, space: dict | None = None) -> dict:
    props = {}
    for k, d in get_space(algorithm, space).items():
        if d[0] == "cat":
            props[k] = {"type": "string", "enum": list(d[1])}
        else:
            props[k] = {"type": "integer" if d[0] == "int" else "number"}
    props["justification"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props)}


def web_json_schema(algorithm: str, space: dict | None = None) -> dict:
    s = config_json_schema(algorithm, space)
    s["properties"]["cited_sources"] = {"type": "array", "items": {"type": "string"}}
    s["required"].append("cited_sources")
    return s


def orchestrator_json_schema(algorithm: str, space: dict | None = None) -> dict:
    return {
        "type": "object",
        "properties": {
            "final": config_json_schema(algorithm, space),
            "disagreements": {"type": "array", "items": {
                "type": "object",
                "properties": {"parameter": {"type": "string"}, "decision": {"type": "string"},
                               "reason": {"type": "string"}},
                "required": ["parameter", "decision", "reason"]}},
            "verdict": {"type": "string"},
        },
        "required": ["final", "disagreements", "verdict"],
    }


# --------------------------------------------------------------- validation
def validate_config(algorithm: str, data, space: dict | None = None) -> tuple[dict, str]:
    """Renvoie (paramètres, justification). Lève SchemaError si un champ est absent ou hors domaine."""
    sp = get_space(algorithm, space)
    if not isinstance(data, dict):
        raise SchemaError("Configuration absente ou mal formée.")
    missing = [k for k in (*sp, "justification") if k not in data]
    if missing:
        raise SchemaError(f"Champs manquants : {', '.join(missing)}")
    out, errors = {}, []
    for k, d in sp.items():
        v = data[k]
        if d[0] == "cat":
            if v not in d[1]:
                errors.append(f"{k}={v!r} (attendu {list(d[1])})")
            else:
                out[k] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not d[1] <= v <= d[2]:
            errors.append(f"{k}={v!r} (attendu entre {d[1]} et {d[2]})")
        elif d[0] == "int" and int(v) != v:
            errors.append(f"{k}={v!r} (entier attendu)")
        else:
            out[k] = int(v) if d[0] == "int" else round(float(v), 4)
    just = data["justification"]
    if not isinstance(just, str) or len(just.strip()) < 20:
        errors.append("justification absente ou trop courte")
    if errors:
        raise SchemaError("Configuration invalide : " + " ; ".join(errors))
    return out, just.strip()


_CITE = re.compile(r"\[(S\d+)\]")


def validate_web(algorithm: str, data, hit_ids: set[str], space: dict | None = None):
    """Configuration de l'Agent Web + vérification des citations par rapport aux sources réelles."""
    cfg, just = validate_config(algorithm, data, space)
    cited = data.get("cited_sources")
    if not isinstance(cited, list) or not all(isinstance(c, str) for c in cited):
        raise SchemaError("'cited_sources' doit être une liste d'identifiants [S#].")
    cited = [c.strip("[] ") for c in cited]
    in_text = set(_CITE.findall(just))
    unknown = (set(cited) | in_text) - hit_ids
    if unknown:
        raise SchemaError(f"Sources inexistantes citées : {sorted(unknown)} (sources réelles : {sorted(hit_ids)}).")
    if not cited:
        raise SchemaError("Aucune source citée : cite au moins une source [S#] renvoyée par recherche_web.")
    if set(cited) != in_text:
        raise SchemaError("'cited_sources' doit contenir exactement les identifiants cités dans la justification.")
    if re.search(r"https?://", just):
        raise SchemaError("La justification ne doit contenir aucune URL (cite [S#]).")
    return cfg, just, sorted(set(cited), key=lambda s: int(s[1:]))


def validate_orchestrator(algorithm: str, data, space: dict | None = None):
    if not isinstance(data, dict) or "final" not in data:
        raise SchemaError("La décision de l'orchestrateur doit contenir 'final'.")
    cfg, just = validate_config(algorithm, data["final"], space)
    dis = data.get("disagreements", [])
    if not isinstance(dis, list) or not all(
            isinstance(x, dict) and {"parameter", "decision", "reason"} <= x.keys() for x in dis):
        raise SchemaError("'disagreements' doit être une liste d'objets {parameter, decision, reason}.")
    verdict = data.get("verdict")
    if not isinstance(verdict, str) or len(verdict.strip()) < 20:
        raise SchemaError("'verdict' absent ou trop court.")
    return cfg, just, dis, verdict.strip()


def compare_configs(configs: dict[str, dict | None], space: dict) -> list[dict]:
    """Désaccords calculés par Python entre les agents valides (indépendamment de l'orchestrateur)."""
    valid = {a: c for a, c in configs.items() if c}
    if len(valid) < 2:
        return []
    out = []
    for k, d in space.items():
        vals = {a: c[k] for a, c in valid.items()}
        if d[0] == "cat":
            agree = len(set(vals.values())) == 1
        else:
            width = (d[2] - d[1]) or 1
            agree = (max(vals.values()) - min(vals.values())) / width <= 0.10   # tolérance 10 % du domaine
        out.append({"parameter": k, "values": vals, "agree": agree})
    return out


# ------------------------------------------------------------------ résultats
@dataclass
class Source:
    id: str
    title: str
    url: str
    snippet: str = ""
    query: str = ""
    cited: bool = False


@dataclass
class AgentResult:
    agent: str
    model: str
    config: dict | None
    justification: str = ""
    sources: list[Source] = field(default_factory=list)
    error: str | None = None
    elapsed_s: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.config is not None and self.error is None

    def to_dict(self) -> dict:
        return asdict(self)
