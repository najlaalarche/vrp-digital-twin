"""Carte Folium : dépôt, clients numérotés, tournées OSRM colorées par véhicule."""
from __future__ import annotations

from pathlib import Path

import folium

from config.settings import DEPOT_NAME, MAPS_DIR, VEHICLE_COLORS
from core.models import CVRPInstance, Solution


def _num_icon(k: int, color: str) -> folium.DivIcon:
    return folium.DivIcon(icon_size=(22, 22), icon_anchor=(11, 11), html=(
        f'<div style="background:{color};color:#fff;border:1px solid #222;border-radius:11px;'
        f'width:22px;height:22px;line-height:20px;text-align:center;font:bold 10px Segoe UI">'
        f'{k}</div>'))


def build_map(inst: CVRPInstance, sol: Solution | None = None,
              geometries: list[dict] | None = None, approx_routes: bool = False,
              filename: str = "map.html") -> Path:
    lats = [n.lat for n in inst.nodes]
    lons = [n.lon for n in inst.nodes]
    m = folium.Map(location=[sum(lats) / len(lats), sum(lons) / len(lons)], zoom_start=13,
                   tiles="OpenStreetMap", control_scale=True)
    color_of = {}
    if sol is not None:
        for r_idx, (route, v) in enumerate(zip(sol.routes, sol.vehicle_of_route)):
            c = VEHICLE_COLORS[v % len(VEHICLE_COLORS)]
            for node in route[1:-1]:
                color_of[node] = c
            g = geometries[r_idx] if geometries else None
            if g:
                pts = [[la, lo] for lo, la in g["geometry"]]
                tip = (f"Véhicule {v + 1} — {g['distance_m'] / 1000:.2f} km, "
                       f"{g['duration_s'] / 60:.0f} min"
                       + (" (APPROXIMATION : segments droits)" if approx_routes else ""))
            else:
                pts = [[inst.nodes[k].lat, inst.nodes[k].lon] for k in route]
                tip = f"Véhicule {v + 1} (APPROXIMATION : segments droits)"
            folium.PolyLine(pts, color=c, weight=4, opacity=0.85, tooltip=tip,
                            dash_array="6" if (approx_routes or not g) else None).add_to(m)
    d = inst.nodes[0]
    folium.Marker([d.lat, d.lon], tooltip=f"Dépôt — {DEPOT_NAME}",
                  icon=folium.Icon(color="black", icon="home")).add_to(m)
    for n in inst.nodes[1:]:
        folium.Marker([n.lat, n.lon], icon=_num_icon(n.idx, color_of.get(n.idx, "#555")),
                      tooltip=f"Client {n.idx} — demande {n.demand}").add_to(m)
    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])
    if inst.approximate or approx_routes:
        m.get_root().html.add_child(folium.Element(
            '<div style="position:fixed;top:8px;left:50px;z-index:9999;background:#b45309;'
            'color:#fff;padding:4px 8px;font:12px Segoe UI">APPROXIMATION — OSRM indisponible, '
            'distances estimées (haversine × détour)</div>'))
    path = MAPS_DIR / filename
    m.save(str(path))
    return path
