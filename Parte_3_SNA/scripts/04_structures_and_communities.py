"""
Script 04 (Capitolo 4): Analisi strutturale a micro e mesoscala.
- Triad Census (16 configurazioni dirette) + benchmark Small-World vs Erdos-Renyi
- K-Core (Main Core globale e italiano) + Clique massimali
- Ego-Network comparate su 3 archetipi (Top Bridge globale, Roma FCO, Ancona AOI)
- Community Detection (Louvain vs Greedy Modularity sul Globale con validazione geografica;
  confronto a 3 vie Girvan-Newman vs Louvain vs Greedy Modularity sull'Italia)
Genera stats_ch4.json e le figure fig15..fig20.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

from Parte_3_SNA.src.config import PALETTE, OUTPUTS_DIR, RANDOM_SEED
from Parte_3_SNA.src.data_loader import load_bundle, save_json
from Parte_3_SNA.src.structures import (
    analyze_triads_and_small_world,
    analyze_kcore_and_cliques,
    analyze_ego_networks,
    analyze_communities,
)
from Parte_3_SNA.src.plotting import salva_figura, draw_geo_network, get_geo_pos


def main():
    print("=== SCRIPT 04: ANALISI STRUTTURALE (MICRO E MESOSCALA) ===")
    bundle = load_bundle()
    G_dir = bundle["G_dir"]
    G_gcc_undir = bundle["G_gcc_undir"]
    G_eu_gcc = bundle["G_eu_gcc"]
    G_it_gcc = bundle["G_it_gcc"]

    cent_df = pd.read_csv(OUTPUTS_DIR / "centralities_global.csv")

    print("  -> 1) Triad Census e benchmark Small-World...")
    triads_res = analyze_triads_and_small_world(G_dir, G_gcc_undir)

    print("  -> 2) Decomposizione K-Core e Clique massimali...")
    kcore_clq = analyze_kcore_and_cliques(G_gcc_undir, G_it_gcc, G_eu_gcc)

    print("  -> 3) Ego-Network su 3 archetipi (Top Bridge, Roma FCO, Ancona AOI)...")
    top_bridge_node = int(cent_df.sort_values("betweenness", ascending=False).iloc[0]["node"])
    iata_to_node = {d["iata"]: n for n, d in G_gcc_undir.nodes(data=True)}
    fco_node = iata_to_node["FCO"]
    aoi_node = iata_to_node["AOI"]

    ego_graphs, ego_stats = analyze_ego_networks(
        G_gcc_undir,
        {
            "top_bridge": top_bridge_node,
            "roma_fco": fco_node,
            "ancona_aoi": aoi_node,
        },
    )

    print("  -> 4) Community Detection (Louvain, Greedy Modularity, Girvan-Newman)...")
    comm_res = analyze_communities(G_gcc_undir, G_it_gcc)

    # Salva JSON pulito (omettendo i dizionari node_to_comm enormi dal JSON riassuntivo)
    comm_json = {
        "global": {
            k: {kk: vv for kk, vv in v.items() if kk != "node_to_comm"}
            for k, v in comm_res["global"].items()
        },
        "italy": {
            k: ({kk: vv for kk, vv in v.items() if kk != "node_to_comm"} if isinstance(v, dict) else v)
            for k, v in comm_res["italy"].items()
        },
    }
    stats_ch4 = {
        "triads_and_small_world": {k: v for k, v in triads_res.items() if k != "ck_profile"},
        "kcore_and_cliques": kcore_clq,
        "ego_networks": ego_stats,
        "communities": comm_json,
    }
    save_json(stats_ch4, "stats_ch4.json")

    # -----------------------------------------------------------------
    # FIGURA 15: Triad Census (triadi connesse) + Profilo C(k) gerarchico
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))

    tc = triads_res["triad_census"]
    conn_keys = ["021D", "021U", "021C", "111D", "111U", "030T", "030C", "201", "120D", "120U", "120C", "210", "300"]
    vals_tc = [tc[k] for k in conn_keys]
    closed_set = {"030T", "030C", "120D", "120U", "120C", "210", "300"}
    bar_cols = [PALETTE["teal"] if k in closed_set else PALETTE["amber"] for k in conn_keys]

    axes[0].bar(conn_keys, vals_tc, color=bar_cols, edgecolor="white")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Configurazione triadica (codifica M-A-N)")
    axes[0].set_ylabel("Numero di triadi (scala log)")
    axes[0].set_title("(a) Triad census delle configurazioni connesse (arancio = aperte, verde = chiuse)")
    axes[0].tick_params(axis="x", rotation=40, labelsize=8.8)

    ck = triads_res["ck_profile"]
    ks_ck = np.array(list(ck.keys()), dtype=float)
    cs_ck = np.array(list(ck.values()), dtype=float)
    mask_pos = cs_ck > 0
    axes[1].loglog(ks_ck[mask_pos], cs_ck[mask_pos], "o", ms=5.0, color=PALETTE["navy"], alpha=0.80, label="Clustering medio empirico C(k)")
    # Fit di tendenza per k >= 5
    m_fit = (ks_ck >= 5) & mask_pos
    sl_ck, ic_ck = np.polyfit(np.log10(ks_ck[m_fit]), np.log10(cs_ck[m_fit]), 1)
    x_line = np.logspace(np.log10(5), np.log10(ks_ck.max()), 80)
    axes[1].loglog(x_line, 10 ** (ic_ck + sl_ck * np.log10(x_line)), "--", color=PALETTE["crimson"], lw=2.0,
                   label=f"Andamento gerarchico C(k) ~ k^{sl_ck:.2f}")
    sw = triads_res["small_world"]
    axes[1].text(
        0.04, 0.06,
        f"Small-World benchmark vs Erdős–Rényi:\nC = {sw['C_real']:.3f} vs C_ER = {sw['C_rand_ER']:.4f} ({sw['C_ratio_gamma']:.0f}×)\nL = {sw['L_real']:.2f} vs L_ER = {sw['L_rand_ER']:.2f}  ⇒  σ = {sw['sigma_humphries_gurney']:.1f}",
        transform=axes[1].transAxes, fontsize=8.4, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["light_bg"], ec=PALETTE["navy"], lw=0.8),
    )
    axes[1].set_xlabel("Grado k (scala log)")
    axes[1].set_ylabel("Coefficiente di clustering medio C(k) (scala log)")
    axes[1].set_title("(b) Firma gerarchica del clustering locale e verifica Small-World")
    axes[1].legend(fontsize=8.5, loc="upper right", frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig15_triad_census_e_clustering.png", capitolo=4, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 16: K-Core shell distribution + Mappa geografica del Main Core globale
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]})

    gk = kcore_clq["global_kcore"]
    shells = gk["shell_distribution"]
    sk_x = sorted(int(k) for k in shells.keys())
    sk_y = [shells[k] for k in sk_x]
    cols_k = [PALETTE["crimson"] if k == gk["k_max"] else PALETTE["steel"] for k in sk_x]
    axes[0].bar(sk_x, sk_y, color=cols_k, edgecolor="white", width=0.8)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Indice di k-shell (core number)")
    axes[0].set_ylabel("Numero di aeroporti (scala log)")
    axes[0].set_title(f"(a) Decomposizione k-core globale (Main Core: k = {gk['k_max']}, {gk['main_core_nodes_count']} nodi)")
    axes[0].annotate(
        f"Main Core\nk = {gk['k_max']}\n({gk['main_core_nodes_count']} hub)",
        xy=(gk["k_max"], shells[gk["k_max"]]),
        xytext=(gk["k_max"] - 12, shells[gk["k_max"]] * 4.5),
        fontsize=8.8, fontweight="bold", color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["crimson"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
    )

    G_mc = G_gcc_undir.subgraph(gk["main_core_node_ids"]).copy()
    mc_deg = dict(G_mc.degree())
    mc_iata_map = {G_mc.nodes[n]["iata"]: n for n in G_mc.nodes()}
    mc_top_ann = [mc_iata_map[c] for c in ["JFK", "DUB", "LHR", "AMS", "MAD", "FCO", "DME", "ISL", "DXB"] if c in mc_iata_map]
    draw_geo_network(
        axes[1], G_mc, node_values=mc_deg, cmap_name="plasma", use_symlog=False,
        edge_alpha=0.14, edge_color="#FBBF24", edge_lw=0.45,
        node_size_range=(24.0, 135.0), annotate_nodes=mc_top_ann,
        xlim=(-82, 62), ylim=(20, 66), dark_bg=True,
        title=f"(b) Main Core globale ({gk['k_max']}-core: {gk['main_core_nodes_count']} super-hub, densità = {gk['main_core_density']:.3f})",
        cbar_label="Grado nel Main Core",
    )

    plt.tight_layout()
    salva_figura(fig, "fig16_kcore_e_main_core.png", capitolo=4, dpi=300)

    # -----------------------------------------------------------------
    # FIGURA 17: Distribuzione dimensione Clique (Globale/Italia) + Clique massima Italia
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))

    cg_dist = kcore_clq["cliques"]["global"]["size_distribution"]
    cx = sorted(int(k) for k in cg_dist.keys())
    cy = [cg_dist[k] for k in cx]
    axes[0].bar(cx, cy, color=PALETTE["navy"], edgecolor="white")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Dimensione della clique massimale (numero di aeroporti)")
    axes[0].set_ylabel("Numero di clique massimali (scala log)")
    axes[0].set_title(f"(a) Distribuzione clique massimali globali (max = {kcore_clq['cliques']['global']['max_clique_size']} aeroporti)")
    axes[0].text(
        0.96, 0.92,
        f"Totale clique massimali: {kcore_clq['cliques']['global']['total_maximal_cliques']:,}\n"
        f"Clique ≥ 4 nodi: {kcore_clq['cliques']['global']['cliques_ge_4']:,}\n"
        f"Clique massima Italia: {kcore_clq['cliques']['italy']['max_clique_size']} aeroporti",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.32", fc=PALETTE["light_bg"], ec=PALETTE["navy"], lw=0.8),
    )

    # (b) Visualizzazione clique massima italiana (Kamada-Kawai / Circular)
    it_mc_nodes = kcore_clq["cliques"]["italy"]["example_max_clique_nodes"]
    G_it_clq = G_it_gcc.subgraph(it_mc_nodes)
    pos_clq = nx.circular_layout(G_it_clq)
    axes[1].set_facecolor("#F8FAFC")
    nx.draw_networkx_edges(G_it_clq, pos_clq, ax=axes[1], edge_color=PALETTE["steel"], alpha=0.55, width=1.4)
    nx.draw_networkx_nodes(
        G_it_clq, pos_clq, ax=axes[1], node_size=900,
        node_color=PALETTE["navy"], edgecolors=PALETTE["amber"], linewidths=2.0,
    )
    lbl_clq = {n: f"{G_it_clq.nodes[n]['iata']}\n({G_it_clq.nodes[n]['city'][:8]})" for n in G_it_clq.nodes()}
    nx.draw_networkx_labels(G_it_clq, pos_clq, labels=lbl_clq, ax=axes[1], font_size=7.6, font_weight="bold", font_color="white")
    axes[1].set_title(f"(b) Clique massima nel sottografo italiano ({len(it_mc_nodes)} aeroporti completamente interconnessi)")
    axes[1].axis("off")

    plt.tight_layout()
    salva_figura(fig, "fig17_clique_distribuzione_e_massima.png", capitolo=4, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 18: Confronto 3 Ego-Network archetipali (Top Bridge, Roma FCO, Ancona AOI)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.3))
    ego_order = [
        ("top_bridge", "Archetipo 1 — Top Bridge globale"),
        ("roma_fco", "Archetipo 2 — Hub nazionale (Roma FCO)"),
        ("ancona_aoi", "Archetipo 3 — Regionale (Ancona AOI)"),
    ]
    for ax, (ekey, etitle) in zip(axes, ego_order):
        Ge = ego_graphs[ekey]
        st = ego_stats[ekey]
        ego_id = st["node"]
        ax.set_facecolor("#F8FAFC")

        if Ge.number_of_nodes() > 60:
            # Per grandi hub, usiamo layout geografico pulito oppure visualizziamo ego + top 45 alter per grado così è leggibilissimo
            pos_e = get_geo_pos(Ge)
            nx.draw_networkx_edges(Ge, pos_e, ax=ax, alpha=0.05, edge_color=PALETTE["slate"], width=0.35)
            alters = [n for n in Ge.nodes() if n != ego_id]
            ax.scatter([pos_e[n][0] for n in alters], [pos_e[n][1] for n in alters],
                       s=18, c=PALETTE["steel"], alpha=0.82, edgecolors="white", lw=0.25, zorder=3)
            ax.scatter([pos_e[ego_id][0]], [pos_e[ego_id][1]],
                       s=155, c=PALETTE["crimson"], marker="*", edgecolors=PALETTE["navy"], lw=0.8, zorder=5)
            ax.set_xlabel("Longitudine (°)")
            ax.set_ylabel("Latitudine (°)")
            ax.grid(True, alpha=0.4)
        else:
            pos_e = nx.spring_layout(Ge, seed=RANDOM_SEED, k=0.8)
            nx.draw_networkx_edges(Ge, pos_e, ax=ax, alpha=0.45, edge_color=PALETTE["steel"], width=1.2)
            node_cols = [PALETTE["crimson"] if n == ego_id else PALETTE["steel"] for n in Ge.nodes()]
            node_sz = [620 if n == ego_id else 320 for n in Ge.nodes()]
            nx.draw_networkx_nodes(Ge, pos_e, ax=ax, node_color=node_cols, node_size=node_sz, edgecolors=PALETTE["navy"], linewidths=1.0)
            lbls = {n: Ge.nodes[n]["iata"] for n in Ge.nodes()}
            nx.draw_networkx_labels(Ge, pos_e, labels=lbls, ax=ax, font_size=7.8, font_weight="bold", font_color="white")
            ax.axis("off")

        ax.set_title(
            f"{etitle}: {st['iata']}\n"
            f"Alter={st['n_alters']} | Densità alter={st['alter_density_clustering']:.3f} | Eff. size={st['burt_effective_size']:.1f}",
            fontsize=9.8,
        )

    plt.tight_layout()
    salva_figura(fig, "fig18_ego_network_tre_archetipi.png", capitolo=4, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 19: Community Detection globale (Louvain) + Validazione geografica
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    lv = comm_res["global"]["louvain_weighted"]
    n2c_lv = lv["node_to_comm"]
    n_comms_lv = lv["n_communities"]
    # Coloriamo le top 12 community con colori distinti ad alto contrasto su sfondo chiaro
    cat_palette = [
        "#1D4ED8", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2",
        "#BE185D", "#4D7C0F", "#B45309", "#0F766E", "#4338CA", "#E11D48",
    ]
    ax_m = axes[0]
    ax_m.set_facecolor("#F4F7FB")
    pos_g = get_geo_pos(G_gcc_undir)
    for cid in range(min(12, n_comms_lv)):
        cnodes = [n for n, c in n2c_lv.items() if c == cid]
        prof = lv["profiles"][cid]
        ax_m.scatter(
            [pos_g[n][0] for n in cnodes],
            [pos_g[n][1] for n in cnodes],
            s=13, color=cat_palette[cid % len(cat_palette)], alpha=0.88,
            label=f"C{cid} ({prof['dominant_region'][:10]}, n={prof['size']})",
            edgecolors="white", linewidths=0.2,
        )
    other_nodes = [n for n, c in n2c_lv.items() if c >= 12]
    if other_nodes:
        ax_m.scatter([pos_g[n][0] for n in other_nodes], [pos_g[n][1] for n in other_nodes],
                     s=9, color="#64748B", alpha=0.75, label=f"Altre ({len(other_nodes)} nodi)")
    ax_m.set_xlim(-175, 180)
    ax_m.set_ylim(-60, 78)
    ax_m.set_xlabel("Longitudine (°)")
    ax_m.set_ylabel("Latitudine (°)")
    ax_m.grid(True, color="#CBD5E1", alpha=0.65, lw=0.6, linestyle="--")
    ax_m.set_title(
        f"(a) Comunità Louvain globali ({n_comms_lv} community, Q = {lv['modularity_weighted']:.3f})\n"
        f"Validazione geografica: NMI = {lv['nmi_vs_macro_region']:.3f}, Purezza = {lv['purity_vs_macro_region_pct']:.1f}%"
    )
    ax_m.legend(fontsize=6.6, loc="lower left", ncol=2, framealpha=0.92, facecolor="white", edgecolor=PALETTE["grid"])

    # (b) Matrice di composizione (top 10 community Louvain x 7 macro-regioni)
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

    # -----------------------------------------------------------------
    # FIGURA 20: Confronto a 3 vie sull'Italia (Girvan-Newman vs Louvain vs Greedy)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6))
    pos_it_geo = get_geo_pos(G_it_gcc)
    labels_it = {n: G_it_gcc.nodes[n]["iata"] for n in G_it_gcc.nodes()}
    comm_colors = [PALETTE["navy"], PALETTE["crimson"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"], PALETTE["emerald"], PALETTE["sky"]]

    it_methods = [
        ("girvan_newman", "(a) Italia — Girvan-Newman esatto"),
        ("louvain", "(b) Italia — Algoritmo di Louvain"),
        ("greedy", "(c) Italia — Greedy Modularity (bonus NetworkX)"),
    ]
    for ax, (mkey, mtitle) in zip([axes[0, 0], axes[0, 1], axes[1, 0]], it_methods):
        md = comm_res["italy"][mkey]
        n2c = md["node_to_comm"]
        ax.set_facecolor("#F8FAFC")
        nx.draw_networkx_edges(G_it_gcc, pos_it_geo, ax=ax, alpha=0.25, edge_color=PALETTE["slate"], width=0.9)
        ncols = [comm_colors[n2c[n] % len(comm_colors)] for n in G_it_gcc.nodes()]
        nsz = [120 + G_it_gcc.degree(n) * 18 for n in G_it_gcc.nodes()]
        nx.draw_networkx_nodes(G_it_gcc, pos_it_geo, ax=ax, node_color=ncols, node_size=nsz, edgecolors="white", linewidths=1.0)
        pos_lbl = {n: (x, y + 0.24) for n, (x, y) in pos_it_geo.items()}
        nx.draw_networkx_labels(G_it_gcc, pos_lbl, labels=labels_it, ax=ax, font_size=7.4, font_weight="bold", font_color=PALETTE["navy"])
        ax.set_xlim(6.5, 19.0)
        ax.set_ylim(35.1, 47.4)
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")
        ax.grid(True, alpha=0.4)
        ax.set_title(f"{mtitle}\n{md['n_communities']} community | Q_unw = {md['modularity_unweighted']:.3f} | Q_w = {md['modularity_weighted']:.3f}")

    # (d) Curva di modularità lungo il dendrogramma Girvan-Newman + confronto benchmark
    ax_d = axes[1, 1]
    gn_c = comm_res["italy"]["girvan_newman_curve"]
    xs_gn = [p["n_communities"] for p in gn_c]
    qs_gn = [p["modularity_unweighted"] for p in gn_c]
    ax_d.plot(xs_gn, qs_gn, "o-", color=PALETTE["navy"], lw=2.2, ms=7, label="Girvan-Newman (Q non pesata)")
    ax_d.axhline(comm_res["italy"]["louvain"]["modularity_unweighted"], color=PALETTE["teal"], linestyle="--", lw=1.8,
                 label=f"Louvain (Q = {comm_res['italy']['louvain']['modularity_unweighted']:.3f}, k={comm_res['italy']['louvain']['n_communities']})")
    ax_d.axhline(comm_res["italy"]["greedy"]["modularity_unweighted"], color=PALETTE["amber"], linestyle=":", lw=1.8,
                 label=f"Greedy Mod. (Q = {comm_res['italy']['greedy']['modularity_unweighted']:.3f}, k={comm_res['italy']['greedy']['n_communities']})")
    ax_d.set_xlabel("Numero di community estratte")
    ax_d.set_ylabel("Modularità Q")
    ax_d.set_title("(d) Selezione della partizione ottima e confronto modularità")
    ax_d.legend(fontsize=8.5, frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig20_community_italia_confronto_algoritmi.png", capitolo=4, dpi=320)

    print("=== SCRIPT 04 COMPLETATO CON SUCCESSO ===")


if __name__ == "__main__":
    main()
