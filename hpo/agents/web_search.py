"""Outil de recherche web réel (DuckDuckGo, bibliothèque ddgs, sans clé API) exposé à l'Agent Web.

Les résultats sont numérotés [S1], [S2]… ; l'agent ne peut citer que ces identifiants, ce que
Python vérifie (hpo/agents/schemas.validate_web).
"""
from __future__ import annotations

import json
from typing import Callable

from hpo.agents.schemas import Source

SEARCH_TIMEOUT_S = 15
MAX_RESULTS_PER_SEARCH = 5
MAX_SEARCHES = 5
MAX_SNIPPET = 400

SearchFn = Callable[[str, int], list[dict]]


class WebSearchError(RuntimeError):
    pass


def ddgs_search(query: str, max_results: int) -> list[dict]:
    """Une requête DuckDuckGo ; renvoie des dicts {title, href, body}."""
    try:
        from ddgs import DDGS
    except ImportError as e:
        raise WebSearchError("Bibliothèque ddgs absente (pip install ddgs).") from e
    return DDGS(timeout=SEARCH_TIMEOUT_S).text(query, max_results=max_results) or []


def make_search_tool(search: SearchFn | None = None):
    """Renvoie (outil recherche_web, sources collectées, journal des appels)."""
    search = search or ddgs_search
    hits: list[Source] = []
    calls: list[dict] = []
    seen: set[str] = set()

    def recherche_web(requete: str) -> str:
        """Recherche DuckDuckGo. Renvoie une liste JSON de sources {id, titre, url, extrait} à citer par leur id.

        Args:
            requete: requête courte en anglais (4 à 12 mots).
        """
        requete = " ".join(str(requete).split())[:200]
        if len(calls) >= MAX_SEARCHES:
            calls.append({"requete": requete, "resultats": 0, "erreur": "limite de recherches atteinte"})
            return json.dumps({"erreur": f"limite de {MAX_SEARCHES} recherches atteinte"}, ensure_ascii=False)
        try:
            raw = search(requete, MAX_RESULTS_PER_SEARCH) or []
        except Exception as e:  # noqa: BLE001  (réseau, limitation DuckDuckGo)
            calls.append({"requete": requete, "resultats": 0, "erreur": type(e).__name__})
            return json.dumps({"erreur": f"recherche indisponible ({type(e).__name__})"}, ensure_ascii=False)
        new = []
        for r in raw:
            url = (r.get("href") or r.get("url") or "").strip()
            title = (r.get("title") or "").strip()
            if not url.startswith(("http://", "https://")) or url in seen or not title:
                continue
            seen.add(url)
            s = Source(f"S{len(hits) + 1}", title, url, " ".join((r.get("body") or "").split())[:MAX_SNIPPET],
                       requete)
            hits.append(s)
            new.append({"id": s.id, "titre": s.title, "url": s.url, "extrait": s.snippet})
        calls.append({"requete": requete, "resultats": len(new)})
        return json.dumps(new, ensure_ascii=False)

    return recherche_web, hits, calls
