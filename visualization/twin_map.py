"""Carte Folium du jumeau numérique, pilotée ensuite par JavaScript (runJavaScript) :
la page n'est jamais rechargée pendant la simulation.

API JS exposée (window) :
  twUpdate(obj)            positions des véhicules, état des clients, chemins restants
  twAddZone(lat, lon, r_km, label)   cercle d'une congestion SIMULÉE
"""
from __future__ import annotations

import json
from pathlib import Path

import folium

from config.settings import DEPOT_NAME, MAPS_DIR, VEHICLE_COLORS
from core.models import CVRPInstance, Solution

DONE_COLOR = "#9ca3af"

_JS = r"""
// exécuté après le script Folium qui crée la carte (même bloc <script>)
setTimeout(function () {
  var map = __MAP__;
  var D = __DATA__;
  var TW = window.TW = {map: map, veh: {}, cust: {}, custKey: {}, rem: {}};
  function custIcon(k, color, done, urgent) {
    var bd = urgent ? '2px solid #b91c1c' : (done ? '1px solid #6b7280' : '1px solid #222');
    return L.divIcon({className: '', iconSize: [20, 20], iconAnchor: [10, 10], html:
      '<div style="background:' + color + ';color:#fff;border:' + bd + ';border-radius:10px;width:20px;' +
      'height:20px;line-height:18px;text-align:center;font:bold 9px Segoe UI;box-sizing:border-box;' +
      'opacity:' + (done ? 0.8 : 1) + '">' + k + '</div>'});
  }
  function vehIcon(id, color, label) {
    return L.divIcon({className: '', iconSize: [30, 20], iconAnchor: [15, 10], html:
      '<div title="' + label + '" style="background:' + color + ';color:#fff;border:2px solid #111;' +
      'border-radius:4px;width:30px;height:20px;line-height:16px;text-align:center;' +
      'font:bold 10px Segoe UI;box-sizing:border-box;box-shadow:0 1px 3px rgba(0,0,0,.5)">V' + (id + 1) + '</div>'});
  }
  D.customers.forEach(function (c) {
    TW.cust[c.k] = L.marker([c.lat, c.lon], {icon: custIcon(c.k, c.color, false, false), zIndexOffset: 100})
      .bindTooltip('Client ' + c.k + ' — demande ' + c.demand).addTo(map);
    TW.custKey[c.k] = c.color + '|0|0';
  });
  D.vehicles.forEach(function (v) {
    TW.rem[v.id] = L.polyline([], {color: v.color, weight: 5, opacity: 0.9}).addTo(map);
    TW.veh[v.id] = L.marker([v.lat, v.lon], {icon: vehIcon(v.id, v.color, ''), zIndexOffset: 1000})
      .bindTooltip('Véhicule ' + (v.id + 1)).addTo(map);
  });
  window.twUpdate = function (s) {
    (s.vehicles || []).forEach(function (v) {
      var m = TW.veh[v.id]; if (!m) return;
      m.setLatLng([v.lat, v.lon]);
      m.setTooltipContent('Véhicule ' + (v.id + 1) + ' — ' + v.label);
    });
    if (s.customers) {
      for (var k in s.customers) {
        var c = s.customers[k], key = c.color + '|' + (c.done ? 1 : 0) + '|' + (c.urgent ? 1 : 0);
        if (TW.cust[k] && TW.custKey[k] !== key) {
          TW.cust[k].setIcon(custIcon(k, c.color, c.done, c.urgent));
          TW.custKey[k] = key;
        }
      }
    }
    if (s.paths) {
      for (var id in s.paths) {
        if (!TW.rem[id]) continue;
        TW.rem[id].setLatLngs(s.paths[id].pts);
        TW.rem[id].setStyle({dashArray: s.paths[id].approx ? '6' : null});
      }
    }
    return true;
  };
  window.twAddZone = function (lat, lon, r, label) {
    L.circle([lat, lon], {radius: r * 1000, color: '#b91c1c', weight: 2, dashArray: '5',
      fillColor: '#ef4444', fillOpacity: 0.12}).bindTooltip(label).addTo(map);
    return true;
  };
  window.twReady = true;
}, 0);
"""


def build_twin_map(inst: CVRPInstance, sol: Solution, geometries: list[dict] | None,
                   filename: str = "map_twin.html") -> Path:
    """Tournées initiales (pâles), dépôt, clients et véhicules (couleurs de l'onglet 1)."""
    lats = [n.lat for n in inst.nodes]
    lons = [n.lon for n in inst.nodes]
    m = folium.Map(location=[sum(lats) / len(lats), sum(lons) / len(lons)], zoom_start=13,
                   tiles="OpenStreetMap", control_scale=True)
    color_of: dict[int, str] = {}
    for r_idx, (route, v) in enumerate(zip(sol.routes, sol.vehicle_of_route)):
        c = VEHICLE_COLORS[v % len(VEHICLE_COLORS)]
        for node in route[1:-1]:
            color_of[node] = c
        g = geometries[r_idx] if geometries and r_idx < len(geometries) else None
        pts = ([[la, lo] for lo, la in g["geometry"]] if g else
               [[inst.nodes[k].lat, inst.nodes[k].lon] for k in route])
        folium.PolyLine(pts, color=c, weight=3, opacity=0.35,
                        tooltip=f"Tournée initiale — véhicule {v + 1}"
                                + ("" if g else " (APPROXIMATION : segments droits)"),
                        dash_array=None if g else "6").add_to(m)
    d = inst.nodes[0]
    folium.Marker([d.lat, d.lon], tooltip=f"Dépôt — {DEPOT_NAME}",
                  icon=folium.Icon(color="black", icon="home")).add_to(m)
    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])
    data = {"customers": [{"k": n.idx, "lat": n.lat, "lon": n.lon, "demand": n.demand,
                           "color": color_of.get(n.idx, "#555")} for n in inst.nodes[1:]],
            "vehicles": [{"id": v, "lat": d.lat, "lon": d.lon,
                          "color": VEHICLE_COLORS[v % len(VEHICLE_COLORS)]}
                         for v in range(len(inst.capacities))]}
    m.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:22px;left:8px;z-index:9999;background:rgba(255,255,255,.9);'
        'border:1px solid #9ca3af;padding:3px 6px;font:11px Segoe UI;color:#374151">'
        'Trait pâle : tournée initiale · trait plein : trajet restant · gris : client livré · '
        'cercle rouge : congestion <b>SIMULÉE</b></div>'))
    m.get_root().script.add_child(folium.Element(
        _JS.replace("__MAP__", m.get_name()).replace("__DATA__", json.dumps(data))))
    path = MAPS_DIR / filename
    m.save(str(path))
    return path
