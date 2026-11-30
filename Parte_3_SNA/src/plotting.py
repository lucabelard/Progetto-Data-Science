"""
Modulo grafico centralizzato per la Social Network Analysis su OpenFlights.
Armonizza tutti i grafici con la palette Deep Navy & Steel Blue di main.tex
e implementa visualizzazioni geografiche (lon, lat), topologiche (NetworkX) e logo di copertina.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np
import seaborn as sns
import networkx as nx

from .config import FIGURES_DIR, CHAPTER_IMG_DIRS, RELAZIONE_DIR, OUTPUTS_DIR, PALETTE

_COUNTRY_POLYGONS_CACHE = None


def _load_country_polygons():
    """Carica e mette in cache i poligoni delle nazioni da world_countries.geojson."""
    global _COUNTRY_POLYGONS_CACHE
    if _COUNTRY_POLYGONS_CACHE is not None:
        return _COUNTRY_POLYGONS_CACHE
    geojson_path = OUTPUTS_DIR / "world_countries.geojson"
    if not geojson_path.exists():
        _COUNTRY_POLYGONS_CACHE = []
        return _COUNTRY_POLYGONS_CACHE
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    polys = []
    for feat in data.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon" and coords:
            polys.append(np.asarray(coords[0], dtype=float))
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    polys.append(np.asarray(poly[0], dtype=float))
    _COUNTRY_POLYGONS_CACHE = polys
    return _COUNTRY_POLYGONS_CACHE


def draw_world_basemap(
    ax: plt.Axes,
    ocean_color: str = "#E6EFF8",
    land_color: str = "#FFFFFF",
    border_color: str = "#94A3B8",
    border_lw: float = 0.45,
):
    """Disegna lo sfondo geografico con mari e confini nazionali/continentali."""
    ax.set_facecolor(ocean_color)
    polys = _load_country_polygons()
    if polys:
        pc = PolyCollection(
            polys,
            facecolors=land_color,
            edgecolors=border_color,
            linewidths=border_lw,
            zorder=0,
        )
        ax.add_collection(pc)


def setup_style():
    """Configura lo stile tipografico coerente per tutta la relazione."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": PALETTE["grid"],
        "axes.linewidth": 0.9,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["navy"],
        "axes.labelsize": 10.5,
        "axes.labelcolor": PALETTE["slate"],
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "grid.color": "#E2E8F0",
        "grid.alpha": 0.75,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


setup_style()


def salva_figura(fig: plt.Figure, nome_file: str, capitolo: int, dpi: int = 300) -> Path:
    """Salva la figura sia in Parte_3_SNA/figures/ sia nella cartella img del capitolo."""
    p_central = FIGURES_DIR / nome_file
    p_chapter = CHAPTER_IMG_DIRS[capitolo] / nome_file
    fig.savefig(p_central, dpi=dpi, bbox_inches="tight")
    shutil.copy2(p_central, p_chapter)
    plt.close(fig)
    print(f"  [OK] Salvata figura Cap.{capitolo}: {nome_file} ({dpi} DPI)")
    return p_chapter


def get_geo_pos(G: nx.Graph) -> Dict[int, Tuple[float, float]]:
    """Restituisce il dizionario {nodo: (lon, lat)} per il layout geografico."""
    return {n: (d["lon"], d["lat"]) for n, d in G.nodes(data=True)}


def _get_high_contrast_cmap(cmap_name: str):
    """Restituisce una colormap senza toni quasi-bianchi, perfettamente leggibile su sfondo chiaro."""
    if cmap_name in ("warm_light", "plasma", "YlOrRd"):
        base = plt.get_cmap("YlOrRd")
        return mcolors.LinearSegmentedColormap.from_list(
            "YlOrRd_hc", base(np.linspace(0.22, 0.98, 256))
        )
    return plt.get_cmap(cmap_name)


def draw_geo_network(
    ax: plt.Axes,
    G: nx.Graph,
    node_values: Optional[Dict[int, float]] = None,
    cmap_name: str = "warm_light",
    use_symlog: bool = True,
    linthresh: float = 0.005,
    edge_alpha: float = 0.10,
    edge_color: str = "#64748B",
    edge_lw: float = 0.42,
    max_edges_draw: Optional[int] = None,
    node_size_range: Tuple[float, float] = (8.0, 165.0),
    annotate_nodes: Optional[Iterable[int]] = None,
    xlim: Tuple[float, float] = (-175, 180),
    ylim: Tuple[float, float] = (-60, 78),
    dark_bg: bool = False,
    title: str = "",
    cbar_label: str = "",
    add_colorbar: bool = True,
):
    """
    Disegna una rete aeroportuale in coordinate geografiche (lon, lat) usando LineCollection
    su sfondo cartografico chiaro ad alto contrasto con confini nazionali e continentali.
    """
    draw_world_basemap(ax)

    pos = get_geo_pos(G)

    # Selezione archi (evitando linee che attraversano il dateline >180 deg di longitudine)
    edges_list = list(G.edges(data=True))
    if max_edges_draw is not None and len(edges_list) > max_edges_draw:
        edges_list.sort(key=lambda x: x[2].get("weight", 1), reverse=True)
        edges_list = edges_list[:max_edges_draw]

    segments = []
    for u, v, _ in edges_list:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        if abs(x1 - x2) <= 185:  # evita strisce orizzontali sul meridiano 180
            segments.append([(x1, y1), (x2, y2)])

    # Colori archi ben visibili su sfondo chiaro
    eff_edge_color = "#64748B" if edge_color in ("#60A5FA", "#FBBF24") else edge_color
    eff_edge_alpha = min(0.45, max(edge_alpha * 1.65, 0.08))
    if segments:
        lc = LineCollection(segments, colors=eff_edge_color, linewidths=max(edge_lw, 0.42), alpha=eff_edge_alpha, zorder=1)
        ax.add_collection(lc)

    nodes_ordered = list(G.nodes())
    if node_values is not None:
        # Disegna i nodi con valore più alto sopra (z-order)
        nodes_ordered.sort(key=lambda n: node_values.get(n, 0.0))
        vals = np.array([node_values.get(n, 0.0) for n in nodes_ordered], dtype=float)
        vmin, vmax = float(vals.min()), float(vals.max())
        norm_vals = (vals - vmin) / (vmax - vmin + 1e-12)
        sizes = node_size_range[0] + (norm_vals ** 1.35) * (node_size_range[1] - node_size_range[0])
        if use_symlog and vmax > 0:
            norm = mcolors.SymLogNorm(linthresh=max(linthresh, vmax * 0.015), linscale=0.8, vmin=vmin, vmax=vmax)
        else:
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        xs = [pos[n][0] for n in nodes_ordered]
        ys = [pos[n][1] for n in nodes_ordered]
        sc = ax.scatter(
            xs, ys, c=vals, s=sizes, cmap=_get_high_contrast_cmap(cmap_name),
            norm=norm, edgecolors="#1E293B",
            linewidths=0.35, alpha=0.94, zorder=3
        )
        if add_colorbar:
            cb = plt.colorbar(sc, ax=ax, fraction=0.028, pad=0.018, shrink=0.82)
            cb.set_label(cbar_label, fontsize=9, color=PALETTE["slate"])
            cb.ax.tick_params(labelsize=8)
    else:
        xs = [pos[n][0] for n in nodes_ordered]
        ys = [pos[n][1] for n in nodes_ordered]
        degs = np.array([G.degree(n) for n in nodes_ordered], dtype=float)
        norm_d = degs / (degs.max() + 1e-12)
        sizes = node_size_range[0] + (norm_d ** 1.2) * (node_size_range[1] - node_size_range[0])
        sc = ax.scatter(
            xs, ys, s=sizes, c=PALETTE["steel"],
            edgecolors=PALETTE["navy"], linewidths=0.35, alpha=0.90, zorder=3
        )

    if annotate_nodes:
        placed = []
        for n in annotate_nodes:
            if n not in pos:
                continue
            x, y = pos[n]
            iata = G.nodes[n].get("iata", str(n))
            dx, dy = 2.6, 2.2
            for px, py in placed:
                if abs(x - px) < (xlim[1] - xlim[0]) * 0.06 and abs(y - py) < (ylim[1] - ylim[0]) * 0.06:
                    dy = -dy - 2.6
                    dx = -dx
            placed.append((x, y))
            ax.annotate(
                iata,
                xy=(x, y),
                xytext=(dx * 2.2, dy * 2.2),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PALETTE["navy"], lw=0.85, alpha=0.94),
                arrowprops=dict(arrowstyle="-", color=PALETTE["navy"], lw=0.8, alpha=0.85),
                zorder=5,
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Longitudine (°)", fontsize=9.5)
    ax.set_ylabel("Latitudine (°)", fontsize=9.5)
    ax.grid(True, color="#CBD5E1", alpha=0.65, linewidth=0.6, linestyle="--")
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=8)
    return sc


def genera_logo_copertina(G_undir: nx.Graph) -> Path:
    """
    Genera un logo tematico elegante e minimalista per il frontespizio di main.tex:
    silhouette della rete aerea OpenFlights in Deep Navy e Steel Blue con top hub evidenziati.
    """
    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    pos = get_geo_pos(G_undir)
    # Disegna le 2.200 rotte più forti per un aspetto nitido da copertina vettoriale
    edges_sorted = sorted(G_undir.edges(data=True), key=lambda x: x[2].get("weight", 1), reverse=True)[:2200]
    segs = []
    for u, v, _ in edges_sorted:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        if abs(x1 - x2) <= 175:
            segs.append([(x1, y1), (x2, y2)])

    lc = LineCollection(segs, colors=PALETTE["steel"], linewidths=0.45, alpha=0.22, zorder=1)
    ax.add_collection(lc)

    # Tutti i nodi in navy leggero
    xs = [pos[n][0] for n in G_undir.nodes()]
    ys = [pos[n][1] for n in G_undir.nodes()]
    degs = np.array([G_undir.degree(n) for n in G_undir.nodes()], dtype=float)
    sizes = 2.5 + (degs / degs.max()) ** 1.6 * 75.0
    ax.scatter(xs, ys, s=sizes, c=PALETTE["navy"], alpha=0.72, edgecolors="none", zorder=2)

    # Top 15 hub in evidenza Steel/Sky
    top15 = sorted(G_undir.nodes(), key=lambda n: G_undir.degree(n), reverse=True)[:15]
    ax.scatter(
        [pos[n][0] for n in top15],
        [pos[n][1] for n in top15],
        s=58,
        c=PALETTE["amber"],
        edgecolors=PALETTE["navy"],
        linewidths=1.0,
        alpha=0.95,
        zorder=4,
    )

    ax.set_xlim(-168, 178)
    ax.set_ylim(-55, 76)
    ax.axis("off")
    ax.text(
        0.5, -0.06,
        "OPENFLIGHTS GLOBAL AIRLINE NETWORK  •  NETWORKX",
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=10.5, fontweight="bold",
        color=PALETTE["navy"],
        family="sans-serif",
    )

    out_path = RELAZIONE_DIR / "logo_openflights_sna.png"
    fig.savefig(out_path, dpi=350, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)
    print(f"  [OK] Logo copertina generato: {out_path.name}")
    return out_path
