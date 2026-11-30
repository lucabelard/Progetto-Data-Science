"""
Rigenera rapidamente (~10s) le sole 7 figure geografiche con il nuovo stile chiaro
ad alto contrasto, riutilizzando grafi e metriche già calcolati in outputs/.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

from Parte_3_SNA.src.config import PALETTE, REGION_COLORS, OUTPUTS_DIR, RANDOM_SEED
from Parte_3_SNA.src.data_loader import load_bundle
from Parte_3_SNA.src.plotting import salva_figura, draw_geo_network, get_geo_pos, draw_world_basemap


def main():
    bundle = load_bundle()
    G_undir = bundle["G_undir"]
    G_gcc_undir = bundle["G_gcc_undir"]
    G_eu_undir = bundle["G_eu_undir"]
    G_it_undir = bundle["G_it_undir"]
    airlines_eu = bundle["airlines_eu"]

    df_global = pd.read_csv(OUTPUTS_DIR / "centralities_global.csv")
    ch2 = json.loads((OUTPUTS_DIR / "stats_ch2.json").read_text(encoding="utf-8"))
    ch4 = json.loads((OUTPUTS_DIR / "stats_ch4.json").read_text(encoding="utf-8"))
    iata_to_node = {d["iata"]: n for n, d in G_undir.nodes(data=True)}

    # 1) fig01
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    deg_map = dict(G_undir.degree())
    ann_nodes = [iata_to_node[c] for c in ["ORD", "LAX", "MIA", "GRU", "LHR", "FRA", "IST", "DXB", "JNB", "PEK", "SIN", "SYD"] if c in iata_to_node]
    draw_geo_network(
        ax, G_undir, node_values=deg_map, cmap_name="warm_light", use_symlog=True, linthresh=10,
        edge_alpha=0.07, edge_color="#64748B", edge_lw=0.42, max_edges_draw=12000,
        node_size_range=(8.0, 165.0), annotate_nodes=ann_nodes,
        title=f"Rete mondiale OpenFlights ({G_undir.number_of_nodes():,} aeroporti, {G_undir.number_of_edges():,} collegamenti bidirezionali)".replace(",", "."),
        cbar_label="Grado del nodo (destinazioni uniche)",
    )
    salva_figura(fig, "fig01_mappa_rete_globale.png", capitolo=1, dpi=300)

    # 2) fig03
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    ax0 = axes[0]
    draw_world_basemap(ax0, border_lw=0.35)
    for reg, col in REGION_COLORS.items():
        rnodes = [n for n, d in G_undir.nodes(data=True) if d["macro_region"] == reg]
        ax0.scatter([G_undir.nodes[n]["lon"] for n in rnodes], [G_undir.nodes[n]["lat"] for n in rnodes],
                    s=10, c=col, alpha=0.88, label=reg, edgecolors="white", linewidths=0.2)
    ax0.set_xlim(-175, 180)
    ax0.set_ylim(-60, 78)
    ax0.set_title(f"Scala 1: Globale ({G_undir.number_of_nodes()} nodi)")
    ax0.set_xlabel("Longitudine (°)")
    ax0.set_ylabel("Latitudine (°)")
    ax0.grid(True, color="#CBD5E1", alpha=0.65, lw=0.6, linestyle="--")
    ax0.legend(fontsize=6.8, loc="lower left", ncol=2, framealpha=0.94, facecolor="white", edgecolor=PALETTE["grid"])

    eu_ann = [iata_to_node[c] for c in ["LHR", "AMS", "FRA", "CDG", "MAD", "FCO", "ATH", "ARN"] if c in iata_to_node]
    draw_geo_network(
        axes[1], G_eu_undir, node_values=dict(G_eu_undir.degree()), cmap_name="warm_light", use_symlog=True, linthresh=5,
        edge_alpha=0.09, edge_lw=0.42, node_size_range=(10.0, 130.0), annotate_nodes=eu_ann,
        xlim=(-25, 38), ylim=(34, 71), title=f"Scala 2: Europa ({G_eu_undir.number_of_nodes()} nodi)", add_colorbar=False,
    )
    it_ann = [iata_to_node[c] for c in ["FCO", "MXP", "BGY", "VCE", "BLQ", "NAP", "CTA", "PMO", "CAG", "AOI"] if c in iata_to_node]
    draw_geo_network(
        axes[2], G_it_undir, node_values=dict(G_it_undir.degree()), cmap_name="warm_light", use_symlog=False,
        edge_alpha=0.28, edge_lw=0.85, node_size_range=(28.0, 185.0), annotate_nodes=it_ann,
        xlim=(6.3, 19.2), ylim=(35.1, 47.4), title=f"Scala 3: Italia ({G_it_undir.number_of_nodes()} nodi)", add_colorbar=False,
    )
    plt.tight_layout()
    salva_figura(fig, "fig03_confronto_tre_scale.png", capitolo=1, dpi=300)

    # 3) fig06
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    G_lh, G_fr = airlines_eu["LH"], airlines_eu["FR"]
    ast = ch2["airlines_eu_comparison"]
    lh_deg, fr_deg = dict(G_lh.degree()), dict(G_fr.degree())
    draw_geo_network(
        axes[0], G_lh, node_values=lh_deg, cmap_name="warm_light", use_symlog=True, linthresh=3,
        edge_alpha=0.28, edge_color="#475569", edge_lw=0.85,
        node_size_range=(22.0, 230.0),
        annotate_nodes=[n for n, _ in sorted(lh_deg.items(), key=lambda x: x[1], reverse=True)[:5]],
        xlim=(-14, 34), ylim=(35, 67),
        title=f"Modello hub-and-spoke: Lufthansa (LH)\n{ast['LH']['nodes']} aeroporti, {ast['LH']['edges']} rotte | {ast['LH']['pct_edges_touching_top2_hubs']:.1f}% via top 2 hub",
        cbar_label="Grado nella rete LH",
    )
    draw_geo_network(
        axes[1], G_fr, node_values=fr_deg, cmap_name="warm_light", use_symlog=True, linthresh=5,
        edge_alpha=0.14, edge_color="#3B82F6", edge_lw=0.60,
        node_size_range=(18.0, 210.0),
        annotate_nodes=[n for n, _ in sorted(fr_deg.items(), key=lambda x: x[1], reverse=True)[:6]],
        xlim=(-14, 34), ylim=(35, 67),
        title=f"Modello point-to-point: Ryanair (FR)\n{ast['FR']['nodes']} aeroporti, {ast['FR']['edges']} rotte | {ast['FR']['pct_edges_touching_top2_hubs']:.1f}% via top 2 basi",
        cbar_label="Grado nella rete FR",
    )
    plt.tight_layout()
    salva_figura(fig, "fig06_mappa_europa_legacy_vs_lowcost.png", capitolo=2, dpi=300)

    # 4) fig09
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 10.6))
    deg_c = dict(zip(df_global["node"], df_global["degree_centrality"]))
    btw_c = dict(zip(df_global["node"], df_global["betweenness"]))
    draw_geo_network(
        axes[0], G_gcc_undir, node_values=deg_c, cmap_name="warm_light", use_symlog=True, linthresh=0.005,
        edge_alpha=0.055, edge_lw=0.38, max_edges_draw=9000, node_size_range=(8.0, 165.0),
        annotate_nodes=df_global.sort_values("degree_centrality", ascending=False)["node"].head(10).tolist(),
        title="(a) Degree centrality globale (hub con massimo numero di collegamenti diretti)",
        cbar_label="Degree centrality",
    )
    draw_geo_network(
        axes[1], G_gcc_undir, node_values=btw_c, cmap_name="warm_light", use_symlog=True, linthresh=0.002,
        edge_alpha=0.055, edge_lw=0.38, max_edges_draw=9000, node_size_range=(8.0, 180.0),
        annotate_nodes=df_global.sort_values("betweenness", ascending=False)["node"].head(12).tolist(),
        title="(b) Betweenness centrality globale (bridge intercontinentali e colli di bottiglia)",
        cbar_label="Betweenness centrality",
    )
    plt.tight_layout()
    salva_figura(fig, "fig09_mappa_degree_e_betweenness_globale.png", capitolo=3, dpi=300)

    # 5) fig16
    gk = ch4["kcore_and_cliques"]["global_kcore"]
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]})
    shells = gk["shell_distribution"]
    sk_x = sorted(int(k) for k in shells.keys())
    sk_y = [shells[str(k)] if str(k) in shells else shells[k] for k in sk_x]
    cols_k = [PALETTE["crimson"] if k == gk["k_max"] else PALETTE["steel"] for k in sk_x]
    axes[0].bar(sk_x, sk_y, color=cols_k, edgecolor="white", width=0.8)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Indice di k-shell (core number)")
    axes[0].set_ylabel("Numero di aeroporti (scala log)")
    axes[0].set_title(f"(a) Decomposizione k-core globale (Main Core: k = {gk['k_max']}, {gk['main_core_nodes_count']} nodi)")
    mc_y = shells[str(gk["k_max"])] if str(gk["k_max"]) in shells else shells[gk["k_max"]]
    axes[0].annotate(
        f"Main Core\nk = {gk['k_max']}\n({gk['main_core_nodes_count']} hub)",
        xy=(gk["k_max"], mc_y), xytext=(gk["k_max"] - 12, mc_y * 4.5),
        fontsize=8.8, fontweight="bold", color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["crimson"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
    )
    G_mc = G_gcc_undir.subgraph(gk["main_core_node_ids"]).copy()
    mc_iata_map = {G_mc.nodes[n]["iata"]: n for n in G_mc.nodes()}
    mc_ann = [mc_iata_map[c] for c in ["JFK", "DUB", "LHR", "AMS", "MAD", "FCO", "DME", "ISL", "DXB"] if c in mc_iata_map]
    draw_geo_network(
        axes[1], G_mc, node_values=dict(G_mc.degree()), cmap_name="warm_light", use_symlog=False,
        edge_alpha=0.14, edge_color="#64748B", edge_lw=0.50,
        node_size_range=(28.0, 150.0), annotate_nodes=mc_ann,
        xlim=(-82, 62), ylim=(20, 66),
        title=f"(b) Main Core globale ({gk['k_max']}-core: {gk['main_core_nodes_count']} super-hub, densità = {gk['main_core_density']:.3f})",
        cbar_label="Grado nel Main Core",
    )
    plt.tight_layout()
    salva_figura(fig, "fig16_kcore_e_main_core.png", capitolo=4, dpi=300)

    # 6) fig19
    lv_comms = sorted(nx.community.louvain_communities(G_gcc_undir, weight="weight", seed=RANDOM_SEED), key=len, reverse=True)
    n2c_lv = {n: cid for cid, c in enumerate(lv_comms) for n in c}
    lv = ch4["communities"]["global"]["louvain_weighted"]
    n_comms_lv = len(lv_comms)
    cat_palette = [
        "#1D4ED8", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2",
        "#BE185D", "#4D7C0F", "#B45309", "#0F766E", "#4338CA", "#E11D48",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax_m = axes[0]
    draw_world_basemap(ax_m, border_lw=0.40)
    pos_g = get_geo_pos(G_gcc_undir)
    for cid in range(min(12, n_comms_lv)):
        cnodes = [n for n, c in n2c_lv.items() if c == cid]
        prof = lv["profiles"][cid]
        ax_m.scatter([pos_g[n][0] for n in cnodes], [pos_g[n][1] for n in cnodes],
                     s=14, color=cat_palette[cid % len(cat_palette)], alpha=0.88,
                     label=f"C{cid} ({prof['dominant_region'][:10]}, n={prof['size']})",
                     edgecolors="white", linewidths=0.22)
    other_nodes = [n for n, c in n2c_lv.items() if c >= 12]
    if other_nodes:
        ax_m.scatter([pos_g[n][0] for n in other_nodes], [pos_g[n][1] for n in other_nodes],
                     s=10, color="#64748B", alpha=0.75, label=f"Altre ({len(other_nodes)} nodi)")
    ax_m.set_xlim(-175, 180)
    ax_m.set_ylim(-60, 78)
    ax_m.set_xlabel("Longitudine (°)")
    ax_m.set_ylabel("Latitudine (°)")
    ax_m.grid(True, color="#CBD5E1", alpha=0.65, lw=0.6, linestyle="--")
    ax_m.set_title(
        f"(a) Comunità Louvain globali ({n_comms_lv} community, Q = {lv['modularity_weighted']:.3f})\n"
        f"Validazione geografica: NMI = {lv['nmi_vs_macro_region']:.3f}, Purezza = {lv['purity_vs_macro_region_pct']:.1f}%"
    )
    ax_m.legend(fontsize=6.6, loc="lower left", ncol=2, framealpha=0.94, facecolor="white", edgecolor=PALETTE["grid"])

    regions_order = ["Europa", "Nord America", "America Latina", "Asia", "Medio Oriente", "Africa", "Oceania"]
    top_k_c = min(10, n_comms_lv)
    mat_conf = np.zeros((top_k_c, len(regions_order)), dtype=float)
    for cid in range(top_k_c):
        cnodes = [n for n, c in n2c_lv.items() if c == cid]
        for j, reg in enumerate(regions_order):
            mat_conf[cid, j] = 100.0 * sum(1 for n in cnodes if G_gcc_undir.nodes[n]["macro_region"] == reg) / len(cnodes)
    sns.heatmap(
        mat_conf, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100,
        xticklabels=["Eur", "N.Am", "LatAm", "Asia", "M.Or", "Afr", "Oce"],
        yticklabels=[f"C{cid} (n={lv['profiles'][cid]['size']})" for cid in range(top_k_c)],
        ax=axes[1], linewidths=0.6, linecolor="white", cbar_kws={"label": "% nella community"},
    )
    axes[1].set_title("(b) Purezza geografica delle top 10 community (%)")
    axes[1].set_xlabel("Macro-regione geografica")
    plt.tight_layout()
    salva_figura(fig, "fig19_community_globale_louvain_vs_geografia.png", capitolo=4, dpi=300)

    # 7) fig22
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    draw_world_basemap(ax, border_lw=0.45)
    top64_btw = set(df_global.sort_values("betweenness", ascending=False)["node"].head(64).tolist())
    G_after = G_gcc_undir.copy()
    G_after.remove_nodes_from(top64_btw)
    new_gcc = max(nx.connected_components(G_after), key=len)
    disconnected = set(G_after.nodes()) - new_gcc
    ax.scatter([pos_g[n][0] for n in new_gcc], [pos_g[n][1] for n in new_gcc],
               s=10, c="#94A3B8", alpha=0.58, edgecolors="none",
               label=f"Ancora connessi alla GCC ({len(new_gcc)} aeroporti)")
    ax.scatter([pos_g[n][0] for n in disconnected], [pos_g[n][1] for n in disconnected],
               s=26, c="#EA580C", alpha=0.92, edgecolors="white", lw=0.3, zorder=3,
               label=f"Isolati/frammentati ({len(disconnected)} aeroporti)")
    ax.scatter([pos_g[n][0] for n in top64_btw], [pos_g[n][1] for n in top64_btw],
               s=72, c=PALETTE["crimson"], marker="X", edgecolors=PALETTE["navy"], lw=0.6, zorder=5,
               label="Top 2% rimossi per Betweenness (64 bridge critici)")
    for n in df_global.sort_values("betweenness", ascending=False)["node"].head(10).tolist():
        x, y = pos_g[n]
        ax.annotate(
            G_gcc_undir.nodes[n]["iata"], xy=(x, y), xytext=(6, 5), textcoords="offset points",
            fontsize=7.8, fontweight="bold", color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["crimson"], lw=0.85, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color=PALETTE["crimson"], lw=0.7),
            zorder=6,
        )
    ax.set_xlim(-175, 180)
    ax.set_ylim(-60, 78)
    ax.set_xlabel("Longitudine (°)")
    ax.set_ylabel("Latitudine (°)")
    ax.grid(True, color="#CBD5E1", alpha=0.65, lw=0.6, linestyle="--")
    ax.set_title("Impatto geografico della rimozione del 2% degli aeroporti più critici (64 nodi per Betweenness)")
    ax.legend(loc="lower left", fontsize=8.8, framealpha=0.94, facecolor="white", edgecolor=PALETTE["grid"])
    plt.tight_layout()
    salva_figura(fig, "fig22_resilienza_mappa_impatto.png", capitolo=5, dpi=300)
    print("=== TUTTE LE 7 MAPPE GEOGRAFICHE RIGENERATE IN TEMA CHIARO ===")


if __name__ == "__main__":
    main()
