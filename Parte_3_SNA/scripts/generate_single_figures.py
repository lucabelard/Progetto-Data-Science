"""
Genera tutte le figure della relazione SNA come grafici SINGOLI (un solo pannello per immagine)
per massimizzare la leggibilità su pagina A4, usando lo sfondo cartografico Natural Earth 50m
e includendo esclusivamente gli argomenti fondamentali (niente GPG).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import networkx as nx

from Parte_3_SNA.src.config import PALETTE, OUTPUTS_DIR, RANDOM_SEED
from Parte_3_SNA.src.data_loader import load_bundle, load_raw_tables, clean_edges
from Parte_3_SNA.src.plotting import (
    salva_figura, draw_geo_network, get_geo_pos, draw_world_basemap,
)


def main():
    print("=== GENERAZIONE FIGURE SINGOLE AD ALTA LEGGIBILITÀ ===")
    bundle = load_bundle()
    _, edges_raw = load_raw_tables()
    edges_clean, _ = clean_edges(edges_raw)

    G_undir = bundle["G_undir"]
    G_gcc_undir = bundle["G_gcc_undir"]
    G_eu_undir = bundle["G_eu_undir"]
    G_it_undir = bundle["G_it_undir"]
    G_it_gcc = bundle["G_it_gcc"]
    agg = bundle["agg_edges"]

    df_global = pd.read_csv(OUTPUTS_DIR / "centralities_global.csv")
    df_italy = pd.read_csv(OUTPUTS_DIR / "centralities_italy.csv")
    ch1 = json.loads((OUTPUTS_DIR / "stats_ch1.json").read_text(encoding="utf-8"))
    ch2 = json.loads((OUTPUTS_DIR / "stats_ch2.json").read_text(encoding="utf-8"))
    ch4 = json.loads((OUTPUTS_DIR / "stats_ch4.json").read_text(encoding="utf-8"))

    iata_to_node = {d["iata"]: n for n, d in G_undir.nodes(data=True)}
    pos_g = get_geo_pos(G_gcc_undir)
    pos_it_geo = get_geo_pos(G_it_undir)

    # =========================================================================
    # CAPITOLO 1
    # =========================================================================
    # fig02a: Distribuzione pesi
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    w_dir_vals = agg["weight"].value_counts().sort_index()
    w_tot_vals = agg["weight_total"].value_counts().sort_index()
    xs = np.arange(1, 13)
    width = 0.38
    ax.bar(xs - width / 2, [int(w_dir_vals.get(x, 0)) for x in xs], width=width, color=PALETTE["navy"], label="Peso operativo (depurato)")
    ax.bar(xs + width / 2, [int(w_tot_vals.get(x, 0)) for x in xs], width=width, color=PALETTE["sky"], alpha=0.9, label="Peso totale (con codeshare)")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xlabel("Numero di compagnie per arco diretto")
    ax.set_ylabel("Numero di archi (scala logaritmica)")
    ax.set_title("Distribuzione dei pesi sugli archi diretti")
    ax.legend(frameon=True)
    plt.tight_layout()
    salva_figura(fig, "fig02a_distribuzione_pesi.png", capitolo=1, dpi=300)

    # fig02b: Distribuzione distanze
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    dist_series = agg["distance"]
    ax.hist(dist_series, bins=45, color=PALETTE["steel"], edgecolor="white", alpha=0.9)
    ax.axvline(dist_series.median(), color=PALETTE["amber"], linestyle="--", lw=2.0, label=f"Mediana: {dist_series.median():.0f} km")
    ax.axvline(dist_series.mean(), color=PALETTE["crimson"], linestyle=":", lw=2.0, label=f"Media: {dist_series.mean():.0f} km")
    ax.set_xlabel("Distanza geografica della tratta (km)")
    ax.set_ylabel("Numero di collegamenti diretti")
    ax.set_title("Distribuzione delle distanze di volo nel dataset OpenFlights")
    ax.legend(frameon=True)
    plt.tight_layout()
    salva_figura(fig, "fig02b_distribuzione_distanze.png", capitolo=1, dpi=300)

    # fig02c: Top 10 compagnie
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    top_air_codes = list(ch1["top10_airlines_all"].keys())[:10]
    direct_cnts = [int(((edges_clean["airline"] == c) & (edges_clean["codeshare"] == 0)).sum()) for c in top_air_codes]
    cs_cnts = [int(((edges_clean["airline"] == c) & (edges_clean["codeshare"] == 1)).sum()) for c in top_air_codes]
    y_pos = np.arange(len(top_air_codes))[::-1]
    ax.barh(y_pos, direct_cnts, color=PALETTE["navy"], label="Tratte operate direttamente")
    ax.barh(y_pos, cs_cnts, left=direct_cnts, color=PALETTE["amber"], alpha=0.88, label="Tratte in codeshare")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_air_codes, fontweight="bold")
    ax.set_xlabel("Numero di tratte nel dataset")
    ax.set_title("Prime dieci compagnie aeree per numero di tratte")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    salva_figura(fig, "fig02c_top10_compagnie.png", capitolo=1, dpi=300)

    # fig03a: Sottografo Europa
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    eu_ann = [iata_to_node[c] for c in ["LHR", "AMS", "FRA", "CDG", "MAD", "FCO", "ATH", "ARN", "MUC", "VIE"] if c in iata_to_node]
    draw_geo_network(
        ax, G_eu_undir, node_values=dict(G_eu_undir.degree()), cmap_name="warm_light", use_symlog=True, linthresh=5,
        edge_alpha=0.09, edge_lw=0.45, node_size_range=(14.0, 180.0), annotate_nodes=eu_ann,
        xlim=(-25, 38), ylim=(34, 71),
        title=f"Sottografo europeo ({G_eu_undir.number_of_nodes()} aeroporti, {G_eu_undir.number_of_edges()} collegamenti)",
        cbar_label="Grado del nodo",
    )
    plt.tight_layout()
    salva_figura(fig, "fig03a_mappa_europa.png", capitolo=1, dpi=300)

    # =========================================================================
    # CAPITOLO 2
    # =========================================================================
    # fig07a: Italia geografico con sfondo cartografico
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    draw_world_basemap(ax, border_lw=0.6)
    degs_it = dict(G_it_undir.degree())
    vals_it = np.array([degs_it[n] for n in G_it_undir.nodes()], dtype=float)
    sizes_it = 95 + vals_it * 24
    nx.draw_networkx_edges(G_it_undir, pos_it_geo, ax=ax, alpha=0.35, edge_color=PALETTE["steel"], width=1.1)
    sc1 = nx.draw_networkx_nodes(
        G_it_undir, pos_it_geo, ax=ax, node_size=sizes_it,
        node_color=vals_it, cmap=plt.cm.viridis, edgecolors=PALETTE["navy"], linewidths=0.9,
    )
    sc1.set_zorder(3)
    labels_it = {n: G_it_undir.nodes[n]["iata"] for n in G_it_undir.nodes()}
    pos_geo_lbl = {n: (x, y + 0.24) for n, (x, y) in pos_it_geo.items()}
    nx.draw_networkx_labels(G_it_undir, pos_geo_lbl, labels=labels_it, ax=ax, font_size=8.5, font_weight="bold", font_color=PALETTE["navy"])
    cb = plt.colorbar(sc1, ax=ax, fraction=0.038, pad=0.02, shrink=0.82)
    cb.set_label("Grado domestico")
    ax.set_xlim(6.5, 19.0)
    ax.set_ylim(35.1, 47.4)
    ax.set_xlabel("Longitudine (°)")
    ax.set_ylabel("Latitudine (°)")
    ax.grid(True, color="#CBD5E1", alpha=0.6, linestyle="--")
    ax.set_title("Sottografo italiano in proiezione geografica reale (36 aeroporti)")
    plt.tight_layout()
    salva_figura(fig, "fig07a_italia_geografico.png", capitolo=2, dpi=300)

    # fig07b: Italia spring layout
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    ax.set_facecolor("#F8FAFC")
    pos_sp = nx.spring_layout(G_it_gcc, seed=RANDOM_SEED, k=0.75, iterations=120)
    degs_gcc = np.array([G_it_gcc.degree(n) for n in G_it_gcc.nodes()], dtype=float)
    sizes_gcc = 160 + degs_gcc * 28
    nx.draw_networkx_edges(G_it_gcc, pos_sp, ax=ax, alpha=0.28, edge_color=PALETTE["slate"], width=1.0)
    sc2 = nx.draw_networkx_nodes(
        G_it_gcc, pos_sp, ax=ax, node_size=sizes_gcc,
        node_color=degs_gcc, cmap=plt.cm.viridis, edgecolors=PALETTE["navy"], linewidths=0.9,
    )
    labels_gcc = {n: G_it_gcc.nodes[n]["iata"] for n in G_it_gcc.nodes()}
    nx.draw_networkx_labels(G_it_gcc, pos_sp, labels=labels_gcc, ax=ax, font_size=8.4, font_weight="bold", font_color="white")
    cb = plt.colorbar(sc2, ax=ax, fraction=0.038, pad=0.02, shrink=0.82)
    cb.set_label("Grado domestico")
    ax.set_title("Sottografo italiano con spring layout (componente connessa, 34 aeroporti)")
    ax.axis("off")
    plt.tight_layout()
    salva_figura(fig, "fig07b_italia_spring.png", capitolo=2, dpi=300)

    # fig08a & fig08b: Eccentricità Globale e Italia
    for fname, m_dict, label_g in [
        ("fig08a_eccentricita_globale.png", ch2["global"], "Distribuzione delle eccentricità nella rete globale (3.188 nodi)"),
        ("fig08b_eccentricita_italia.png", ch2["italy"], "Distribuzione delle eccentricità nel sottografo italiano (34 nodi)"),
    ]:
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        edist = m_dict["eccentricity_dist"]
        ks = sorted(int(k) for k in edist.keys())
        vs = [edist[str(k)] if str(k) in edist else edist[k] for k in ks]
        colors = [
            PALETTE["teal"] if k == m_dict["radius_gcc"]
            else (PALETTE["crimson"] if k == m_dict["diameter_gcc"] else PALETTE["steel"])
            for k in ks
        ]
        bars = ax.bar(ks, vs, color=colors, edgecolor="white", width=0.65)
        for bar, v in zip(bars, vs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vs) * 0.015, str(v),
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["navy"])
        ax.set_xticks(ks)
        ax.set_xlabel("Eccentricità del nodo (massima distanza geodesica)")
        ax.set_ylabel("Numero di aeroporti")
        ax.set_title(f"{label_g}\nRaggio = {m_dict['radius_gcc']} (verde) | Diametro = {m_dict['diameter_gcc']} (rosso)")
        ax.set_ylim(0, max(vs) * 1.16)
        plt.tight_layout()
        salva_figura(fig, fname, capitolo=2, dpi=300)

    # =========================================================================
    # CAPITOLO 3 (solo le 5 centralità di Networkx.pdf, niente GPG!)
    # =========================================================================
    # fig09a: Mappa Degree globale
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    deg_c = dict(zip(df_global["node"], df_global["degree_centrality"]))
    draw_geo_network(
        ax, G_gcc_undir, node_values=deg_c, cmap_name="warm_light", use_symlog=True, linthresh=0.005,
        edge_alpha=0.055, edge_lw=0.38, max_edges_draw=9000, node_size_range=(8.0, 175.0),
        annotate_nodes=df_global.sort_values("degree_centrality", ascending=False)["node"].head(10).tolist(),
        title="Degree centrality sulla rete globale",
        cbar_label="Degree centrality",
    )
    plt.tight_layout()
    salva_figura(fig, "fig09a_mappa_degree_globale.png", capitolo=3, dpi=300)

    # fig09b: Mappa Betweenness globale
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    btw_c = dict(zip(df_global["node"], df_global["betweenness"]))
    draw_geo_network(
        ax, G_gcc_undir, node_values=btw_c, cmap_name="warm_light", use_symlog=True, linthresh=0.002,
        edge_alpha=0.055, edge_lw=0.38, max_edges_draw=9000, node_size_range=(8.0, 185.0),
        annotate_nodes=df_global.sort_values("betweenness", ascending=False)["node"].head(12).tolist(),
        title="Betweenness centrality sulla rete globale",
        cbar_label="Betweenness centrality",
    )
    plt.tight_layout()
    salva_figura(fig, "fig09b_mappa_betweenness_globale.png", capitolo=3, dpi=300)

    # fig10a..e: Distribuzioni singole delle 5 centralità
    dist_specs = [
        ("fig10a_dist_degree.png", "degree_centrality", "Distribuzione della degree centrality", True, PALETTE["navy"]),
        ("fig10b_dist_closeness.png", "closeness", "Distribuzione della closeness centrality", False, PALETTE["teal"]),
        ("fig10c_dist_betweenness.png", "betweenness", "Distribuzione della betweenness centrality", True, PALETTE["crimson"]),
        ("fig10d_dist_eigenvector.png", "eigenvector", "Distribuzione della eigenvector centrality", True, PALETTE["purple"]),
        ("fig10e_dist_pagerank.png", "pagerank_weighted", "Distribuzione del PageRank pesato (α = 0,85)", True, PALETTE["amber"]),
    ]
    for fname, col, title, log_y, color in dist_specs:
        fig, ax = plt.subplots(figsize=(9.2, 4.6))
        vals = df_global[col].values
        ax.hist(vals, bins=42, color=color, edgecolor="white", alpha=0.88)
        ax.axvline(np.median(vals), color="black", linestyle="--", lw=1.6, label=f"Mediana: {np.median(vals):.4f}")
        ax.axvline(np.mean(vals), color=PALETTE["steel"] if color != PALETTE["steel"] else PALETTE["crimson"],
                   linestyle=":", lw=1.8, label=f"Media: {np.mean(vals):.4f}")
        if log_y:
            ax.set_yscale("log")
            ax.set_ylabel("Frequenza (scala logaritmica)")
        else:
            ax.set_ylabel("Frequenza")
        ax.set_xlabel(title.replace("Distribuzione della ", "").replace("Distribuzione del ", ""))
        ax.set_title(title)
        ax.legend(frameon=True)
        plt.tight_layout()
        salva_figura(fig, fname, capitolo=3, dpi=300)

    # fig11a..c: Top 15 singole (Degree, Betweenness, PageRank)
    bar_specs = [
        ("fig11a_top15_degree.png", "degree_centrality", "Primi quindici aeroporti mondiali per degree centrality", PALETTE["navy"]),
        ("fig11b_top15_betweenness.png", "betweenness", "Primi quindici aeroporti mondiali per betweenness centrality", PALETTE["crimson"]),
        ("fig11c_top15_pagerank.png", "pagerank_weighted", "Primi quindici aeroporti mondiali per PageRank pesato (α = 0,85)", PALETTE["amber"]),
    ]
    for fname, col, title, color in bar_specs:
        fig, ax = plt.subplots(figsize=(9.8, 5.8))
        sub = df_global.sort_values(col, ascending=False).head(15).iloc[::-1]
        labels = [f"{r['iata']} ({r['city']})" for _, r in sub.iterrows()]
        bars = ax.barh(labels, sub[col].values, color=color, alpha=0.90, edgecolor="white")
        vmax = sub[col].max()
        for bar, v in zip(bars, sub[col].values):
            ax.text(v + vmax * 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                    va="center", ha="left", fontsize=8.8, color=PALETTE["navy"], fontweight="bold")
        ax.set_xlim(0, vmax * 1.16)
        ax.set_title(title)
        plt.tight_layout()
        salva_figura(fig, fname, capitolo=3, dpi=300)

    # fig14a..d: Centralità singole sul sottografo italiano (Degree, Closeness, Betweenness, Eigenvector)
    pos_it_kk = nx.kamada_kawai_layout(G_it_gcc)
    labels_it_gcc = {n: G_it_gcc.nodes[n]["iata"] for n in G_it_gcc.nodes()}
    it_cent_specs = [
        ("fig14a_italia_degree.png", "degree_centrality", "Sottografo italiano: degree centrality", False),
        ("fig14b_italia_closeness.png", "closeness", "Sottografo italiano: closeness centrality", False),
        ("fig14c_italia_betweenness.png", "betweenness", "Sottografo italiano: betweenness centrality", True),
        ("fig14d_italia_eigenvector.png", "eigenvector", "Sottografo italiano: eigenvector centrality", False),
    ]
    for fname, col, title, use_symlog in it_cent_specs:
        fig, ax = plt.subplots(figsize=(9.2, 7.0))
        ax.set_facecolor("#F8FAFC")
        vals_map = dict(zip(df_italy["node"], df_italy[col]))
        nlist = list(G_it_gcc.nodes())
        vals_arr = np.array([vals_map[n] for n in nlist], dtype=float)
        vmin, vmax = float(vals_arr.min()), float(vals_arr.max())
        sizes = 240 + ((vals_arr - vmin) / (vmax - vmin + 1e-12)) * 560
        nx.draw_networkx_edges(G_it_gcc, pos_it_kk, ax=ax, alpha=0.28, edge_color=PALETTE["slate"], width=1.0)
        nodes_art = nx.draw_networkx_nodes(
            G_it_gcc, pos_it_kk, nodelist=nlist, node_size=sizes,
            node_color=vals_arr, cmap=plt.cm.plasma, edgecolors=PALETTE["navy"], linewidths=0.9, ax=ax,
        )
        if use_symlog:
            nodes_art.set_norm(mcolors.SymLogNorm(linthresh=0.01, linscale=0.8, vmin=0, vmax=vmax))
        nx.draw_networkx_labels(G_it_gcc, pos_it_kk, labels=labels_it_gcc, ax=ax, font_size=8.4, font_weight="bold", font_color="white")
        cb = plt.colorbar(nodes_art, ax=ax, fraction=0.038, pad=0.02, shrink=0.82)
        cb.set_label(title.split(": ")[1])
        ax.set_title(title)
        ax.axis("off")
        plt.tight_layout()
        salva_figura(fig, fname, capitolo=3, dpi=300)

    # =========================================================================
    # CAPITOLO 4
    # =========================================================================
    kcore_clq = ch4["kcore_and_cliques"]

    # fig17a: Distribuzione clique globali
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    cg_dist = kcore_clq["cliques"]["global"]["size_distribution"]
    cx = sorted(int(k) for k in cg_dist.keys())
    cy = [cg_dist[str(k)] if str(k) in cg_dist else cg_dist[k] for k in cx]
    ax.bar(cx, cy, color=PALETTE["navy"], edgecolor="white")
    ax.set_yscale("log")
    ax.set_xlabel("Dimensione della clique massimale (numero di aeroporti)")
    ax.set_ylabel("Numero di clique (scala logaritmica)")
    ax.set_title(f"Distribuzione delle clique massimali globali (dimensione massima = {kcore_clq['cliques']['global']['max_clique_size']})")
    plt.tight_layout()
    salva_figura(fig, "fig17a_clique_distribuzione.png", capitolo=4, dpi=300)

    # fig17b: Clique massima Italia
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    it_mc_nodes = kcore_clq["cliques"]["italy"]["example_max_clique_nodes"]
    G_it_clq = G_it_gcc.subgraph(it_mc_nodes)
    pos_clq = nx.circular_layout(G_it_clq)
    ax.set_facecolor("#F8FAFC")
    nx.draw_networkx_edges(G_it_clq, pos_clq, ax=ax, edge_color=PALETTE["steel"], alpha=0.6, width=1.8)
    nx.draw_networkx_nodes(G_it_clq, pos_clq, ax=ax, node_size=1400, node_color=PALETTE["navy"], edgecolors=PALETTE["amber"], linewidths=2.2)
    lbl_clq = {n: f"{G_it_clq.nodes[n]['iata']}\n({G_it_clq.nodes[n]['city']})" for n in G_it_clq.nodes()}
    nx.draw_networkx_labels(G_it_clq, pos_clq, labels=lbl_clq, ax=ax, font_size=8.6, font_weight="bold", font_color="white")
    ax.set_title(f"Esempio di clique massima nel sottografo italiano ({len(it_mc_nodes)} aeroporti)")
    ax.axis("off")
    plt.tight_layout()
    salva_figura(fig, "fig17b_clique_massima_italia.png", capitolo=4, dpi=300)

    # fig16a: Distribuzione k-core
    gk = kcore_clq["global_kcore"]
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    shells = gk["shell_distribution"]
    sk_x = sorted(int(k) for k in shells.keys())
    sk_y = [shells[str(k)] if str(k) in shells else shells[k] for k in sk_x]
    cols_k = [PALETTE["crimson"] if k == gk["k_max"] else PALETTE["steel"] for k in sk_x]
    ax.bar(sk_x, sk_y, color=cols_k, edgecolor="white", width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Indice k-core")
    ax.set_ylabel("Numero di aeroporti (scala logaritmica)")
    ax.set_title(f"Distribuzione dei k-core globali (Main Core: k = {gk['k_max']}, {gk['main_core_nodes_count']} aeroporti)")
    plt.tight_layout()
    salva_figura(fig, "fig16a_kcore_distribuzione.png", capitolo=4, dpi=300)

    # fig16b: Mappa Main Core globale
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    G_mc = G_gcc_undir.subgraph(gk["main_core_node_ids"]).copy()
    mc_iata_map = {G_mc.nodes[n]["iata"]: n for n in G_mc.nodes()}
    mc_ann = [mc_iata_map[c] for c in ["JFK", "DUB", "LHR", "AMS", "MAD", "FCO", "DME", "ISL", "DXB"] if c in mc_iata_map]
    draw_geo_network(
        ax, G_mc, node_values=dict(G_mc.degree()), cmap_name="warm_light", use_symlog=False,
        edge_alpha=0.14, edge_color="#64748B", edge_lw=0.50,
        node_size_range=(32.0, 175.0), annotate_nodes=mc_ann,
        xlim=(-82, 62), ylim=(20, 66),
        title=f"Main Core globale ({gk['k_max']}-core: {gk['main_core_nodes_count']} aeroporti, densità = {gk['main_core_density']:.3f})",
        cbar_label="Grado nel Main Core",
    )
    plt.tight_layout()
    salva_figura(fig, "fig16b_main_core_mappa.png", capitolo=4, dpi=300)

    # fig18a, b, c: Ego-network singole (CDG, FCO, AOI)
    for fname, ekey, etitle in [
        ("fig18a_ego_cdg.png", "top_bridge", "Ego-network di Parigi Charles de Gaulle (CDG, 240 alter)"),
        ("fig18b_ego_fco.png", "roma_fco", "Ego-network di Roma Fiumicino (FCO, 162 alter)"),
    ]:
        st = ch4["ego_networks"][ekey]
        ego_id = st["node"]
        Ge = nx.ego_graph(G_gcc_undir, ego_id, radius=1)
        fig, ax = plt.subplots(figsize=(11.5, 6.0))
        draw_world_basemap(ax, border_lw=0.45)
        pos_e = get_geo_pos(Ge)
        nx.draw_networkx_edges(Ge, pos_e, ax=ax, alpha=0.08, edge_color="#64748B", width=0.45)
        alters = [n for n in Ge.nodes() if n != ego_id]
        ax.scatter([pos_e[n][0] for n in alters], [pos_e[n][1] for n in alters],
                   s=26, c=PALETTE["steel"], alpha=0.88, edgecolors="white", lw=0.35, zorder=3, label="Alter (destinazioni dirette)")
        ax.scatter([pos_e[ego_id][0]], [pos_e[ego_id][1]],
                   s=210, c=PALETTE["crimson"], marker="*", edgecolors=PALETTE["navy"], lw=0.9, zorder=5, label=f"Ego ({st['iata']})")
        ax.set_xlim(-130, 145)
        ax.set_ylim(-45, 72)
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")
        ax.grid(True, color="#CBD5E1", alpha=0.6, linestyle="--")
        ax.set_title(etitle)
        ax.legend(loc="lower left", frameon=True, facecolor="white")
        plt.tight_layout()
        salva_figura(fig, fname, capitolo=4, dpi=300)

    # fig18c: Ego-network Ancona AOI
    st_aoi = ch4["ego_networks"]["ancona_aoi"]
    aoi_id = st_aoi["node"]
    Ge_aoi = nx.ego_graph(G_gcc_undir, aoi_id, radius=1)
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    ax.set_facecolor("#F8FAFC")
    pos_aoi = nx.spring_layout(Ge_aoi, seed=RANDOM_SEED, k=0.85)
    nx.draw_networkx_edges(Ge_aoi, pos_aoi, ax=ax, alpha=0.5, edge_color=PALETTE["steel"], width=1.4)
    node_cols = [PALETTE["crimson"] if n == aoi_id else PALETTE["navy"] for n in Ge_aoi.nodes()]
    node_sz = [900 if n == aoi_id else 520 for n in Ge_aoi.nodes()]
    nx.draw_networkx_nodes(Ge_aoi, pos_aoi, ax=ax, node_color=node_cols, node_size=node_sz, edgecolors="white", linewidths=1.4)
    lbls_aoi = {n: Ge_aoi.nodes[n]["iata"] for n in Ge_aoi.nodes()}
    nx.draw_networkx_labels(Ge_aoi, pos_aoi, labels=lbls_aoi, ax=ax, font_size=9.2, font_weight="bold", font_color="white")
    ax.set_title("Ego-network di Ancona Falconara (AOI, 10 alter)")
    ax.axis("off")
    plt.tight_layout()
    salva_figura(fig, "fig18c_ego_aoi.png", capitolo=4, dpi=300)

    # fig19a & fig19b: Community Louvain globale (mappa + heatmap separate)
    lv_comms = sorted(nx.community.louvain_communities(G_gcc_undir, weight="weight", seed=RANDOM_SEED), key=len, reverse=True)
    n2c_lv = {n: cid for cid, c in enumerate(lv_comms) for n in c}
    lv = ch4["communities"]["global"]["louvain_weighted"]
    n_comms_lv = len(lv_comms)
    cat_palette = [
        "#1D4ED8", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2",
        "#BE185D", "#4D7C0F", "#B45309", "#0F766E", "#4338CA", "#E11D48",
    ]
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    draw_world_basemap(ax, border_lw=0.45)
    for cid in range(min(12, n_comms_lv)):
        cnodes = [n for n, c in n2c_lv.items() if c == cid]
        prof = lv["profiles"][cid]
        ax.scatter([pos_g[n][0] for n in cnodes], [pos_g[n][1] for n in cnodes],
                   s=18, color=cat_palette[cid % len(cat_palette)], alpha=0.88,
                   label=f"C{cid} ({prof['dominant_region'][:10]}, n={prof['size']})",
                   edgecolors="white", linewidths=0.25)
    other_nodes = [n for n, c in n2c_lv.items() if c >= 12]
    if other_nodes:
        ax.scatter([pos_g[n][0] for n in other_nodes], [pos_g[n][1] for n in other_nodes],
                   s=12, color="#64748B", alpha=0.75, label=f"Altre ({len(other_nodes)} nodi)")
    ax.set_xlim(-175, 180)
    ax.set_ylim(-60, 78)
    ax.set_xlabel("Longitudine (°)")
    ax.set_ylabel("Latitudine (°)")
    ax.grid(True, color="#CBD5E1", alpha=0.6, linestyle="--")
    ax.set_title(f"Community globali individuate da Louvain ({n_comms_lv} community, modularità Q = {lv['modularity_weighted']:.3f})")
    ax.legend(fontsize=7.6, loc="lower left", ncol=2, framealpha=0.94, facecolor="white", edgecolor=PALETTE["grid"])
    plt.tight_layout()
    salva_figura(fig, "fig19a_community_louvain_mappa.png", capitolo=4, dpi=300)

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    regions_order = ["Europa", "Nord America", "America Latina", "Asia", "Medio Oriente", "Africa", "Oceania"]
    top_k_c = min(10, n_comms_lv)
    mat_conf = np.zeros((top_k_c, len(regions_order)), dtype=float)
    for cid in range(top_k_c):
        cnodes = [n for n, c in n2c_lv.items() if c == cid]
        for j, reg in enumerate(regions_order):
            mat_conf[cid, j] = 100.0 * sum(1 for n in cnodes if G_gcc_undir.nodes[n]["macro_region"] == reg) / len(cnodes)
    sns.heatmap(
        mat_conf, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100,
        xticklabels=["Europa", "Nord Am.", "Am. Lat.", "Asia", "M. Oriente", "Africa", "Oceania"],
        yticklabels=[f"C{cid} (n={lv['profiles'][cid]['size']})" for cid in range(top_k_c)],
        ax=ax, linewidths=0.7, linecolor="white", cbar_kws={"label": "% nella community"},
    )
    ax.set_title("Corrispondenza tra le prime dieci community Louvain e le macro-regioni (%)")
    ax.set_xlabel("Macro-regione geografica")
    plt.tight_layout()
    salva_figura(fig, "fig19b_community_louvain_purezza.png", capitolo=4, dpi=300)

    # fig20a, b, c: Community Italia singole (Girvan-Newman, Louvain, Greedy Modularity) con sfondo Italia
    it_louvain = sorted(nx.community.louvain_communities(G_it_gcc, weight="weight", seed=RANDOM_SEED), key=len, reverse=True)
    it_greedy = sorted(nx.community.greedy_modularity_communities(G_it_gcc, weight="weight"), key=len, reverse=True)
    gn_gen = nx.community.girvan_newman(G_it_gcc)
    it_gn = sorted([set(c) for c in next(gn_gen)], key=len, reverse=True)

    comm_colors = [PALETTE["navy"], PALETTE["crimson"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"]]
    pos_it_gcc_geo = get_geo_pos(G_it_gcc)
    for fname, comms, title in [
        ("fig20a_italia_girvan_newman.png", it_gn, f"Sottografo italiano: community Girvan-Newman ({len(it_gn)} community, Q = 0,000)"),
        ("fig20b_italia_louvain.png", it_louvain, f"Sottografo italiano: community Louvain ({len(it_louvain)} community, Q = 0,183)"),
        ("fig20c_italia_greedy.png", it_greedy, f"Sottografo italiano: community Greedy Modularity ({len(it_greedy)} community, Q = 0,187)"),
    ]:
        n2c = {n: cid for cid, c in enumerate(comms) for n in c}
        fig, ax = plt.subplots(figsize=(8.8, 7.4))
        draw_world_basemap(ax, border_lw=0.6)
        nx.draw_networkx_edges(G_it_gcc, pos_it_gcc_geo, ax=ax, alpha=0.28, edge_color=PALETTE["slate"], width=1.0)
        ncols = [comm_colors[n2c[n] % len(comm_colors)] for n in G_it_gcc.nodes()]
        nsz = [160 + G_it_gcc.degree(n) * 22 for n in G_it_gcc.nodes()]
        sc = nx.draw_networkx_nodes(G_it_gcc, pos_it_gcc_geo, ax=ax, node_color=ncols, node_size=nsz, edgecolors="white", linewidths=1.2)
        sc.set_zorder(3)
        pos_lbl = {n: (x, y + 0.25) for n, (x, y) in pos_it_gcc_geo.items()}
        nx.draw_networkx_labels(G_it_gcc, pos_lbl, labels=labels_it_gcc, ax=ax, font_size=8.4, font_weight="bold", font_color=PALETTE["navy"])
        ax.set_xlim(6.5, 19.0)
        ax.set_ylim(35.1, 47.4)
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")
        ax.grid(True, color="#CBD5E1", alpha=0.6, linestyle="--")
        ax.set_title(title)
        plt.tight_layout()
        salva_figura(fig, fname, capitolo=4, dpi=300)

    print("=== TUTTE LE FIGURE SINGOLE GENERATE CON SUCCESSO ===")


if __name__ == "__main__":
    main()
