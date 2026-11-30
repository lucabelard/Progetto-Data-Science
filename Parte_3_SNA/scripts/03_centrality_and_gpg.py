"""
Script 03 (Capitolo 3): Calcolo di tutte le misure di centralità (Degree, Closeness,
Betweenness, Eigenvector, PageRank) e Geometric Potential Gain (GPG) per delta in {0.25, 0.50, 0.75}
sulla Giant Component globale e sul sottografo italiano.
Genera stats_ch3.json, centralities_global.csv e le figure fig09..fig14.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import networkx as nx

from Parte_3_SNA.src.config import PALETTE, GPG_DELTAS, OUTPUTS_DIR, RANDOM_SEED
from Parte_3_SNA.src.data_loader import load_bundle, save_json
from Parte_3_SNA.src.metrics import compute_all_centralities
from Parte_3_SNA.src.plotting import salva_figura, draw_geo_network


def main():
    print("=== SCRIPT 03: MISURE DI CENTRALITÀ E GEOMETRIC POTENTIAL GAIN ===")
    bundle = load_bundle()
    G_gcc_dir = bundle["G_gcc_dir"]
    G_gcc_undir = bundle["G_gcc_undir"]
    G_it_dir = bundle["G_it_dir"]
    G_it_gcc = bundle["G_it_gcc"]
    G_it_gcc_dir = G_it_dir.subgraph(G_it_gcc.nodes()).copy()

    print("  -> Calcolo centralità e GPG sulla Giant Component globale (3.188 nodi)...")
    df_global, sum_global = compute_all_centralities(G_gcc_dir, G_gcc_undir, GPG_DELTAS, compute_geo_closeness=True)
    df_global.to_csv(OUTPUTS_DIR / "centralities_global.csv", index=False)

    print("  -> Calcolo centralità e GPG sul sottografo italiano (34 nodi)...")
    df_italy, sum_italy = compute_all_centralities(G_it_gcc_dir, G_it_gcc, GPG_DELTAS, compute_geo_closeness=True)
    df_italy.to_csv(OUTPUTS_DIR / "centralities_italy.csv", index=False)

    # Verifica monotonia matematica GPG: GPG(0.25) <= GPG(0.50) <= GPG(0.75) per ogni nodo
    assert np.all(df_global["gpg_25"] <= df_global["gpg_50"] + 1e-9), "Violazione monotonia GPG 0.25 <= 0.50"
    assert np.all(df_global["gpg_50"] <= df_global["gpg_75"] + 1e-9), "Violazione monotonia GPG 0.50 <= 0.75"

    stats_ch3 = {
        "global": sum_global,
        "italy": sum_italy,
    }
    save_json(stats_ch3, "stats_ch3.json")

    # -----------------------------------------------------------------
    # FIGURA 9: Mappe globali di Degree e Betweenness (stile SymLogNorm Networkx.pdf)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 10.6))
    deg_map = dict(zip(df_global["node"], df_global["degree_centrality"]))
    btw_map = dict(zip(df_global["node"], df_global["betweenness"]))

    top_deg_nodes = df_global.sort_values("degree_centrality", ascending=False)["node"].head(10).tolist()
    top_btw_nodes = df_global.sort_values("betweenness", ascending=False)["node"].head(12).tolist()

    draw_geo_network(
        axes[0], G_gcc_undir, node_values=deg_map, cmap_name="plasma", use_symlog=True, linthresh=0.005,
        edge_alpha=0.04, edge_color="#60A5FA", edge_lw=0.3, max_edges_draw=9000,
        node_size_range=(5.0, 145.0), annotate_nodes=top_deg_nodes,
        dark_bg=True,
        title="(a) Degree centrality globale (hub con massimo numero di collegamenti diretti)",
        cbar_label="Degree centrality",
    )
    draw_geo_network(
        axes[1], G_gcc_undir, node_values=btw_map, cmap_name="plasma", use_symlog=True, linthresh=0.002,
        edge_alpha=0.04, edge_color="#60A5FA", edge_lw=0.3, max_edges_draw=9000,
        node_size_range=(5.0, 165.0), annotate_nodes=top_btw_nodes,
        dark_bg=True,
        title="(b) Betweenness centrality globale (bridge intercontinentali e colli di bottiglia)",
        cbar_label="Betweenness centrality",
    )
    plt.tight_layout()
    salva_figura(fig, "fig09_mappa_degree_e_betweenness_globale.png", capitolo=3, dpi=300)

    # -----------------------------------------------------------------
    # FIGURA 10: Pannello 2x3 delle distribuzioni delle 6 metriche di centralità
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.5))
    specs = [
        ("degree_centrality", "Degree centrality", True, PALETTE["navy"]),
        ("closeness", "Closeness centrality (hop)", False, PALETTE["teal"]),
        ("betweenness", "Betweenness centrality", True, PALETTE["crimson"]),
        ("eigenvector", "Eigenvector centrality", True, PALETTE["purple"]),
        ("pagerank_weighted", "PageRank pesato (α = 0,85)", True, PALETTE["amber"]),
        ("gpg_50", "Geometric Potential Gain (δ = 0,50)", False, PALETTE["steel"]),
    ]
    for ax, (col, title, log_y, color) in zip(axes.flat, specs):
        vals = df_global[col].values
        ax.hist(vals, bins=42, color=color, edgecolor="white", alpha=0.86)
        ax.axvline(np.median(vals), color="black", linestyle="--", lw=1.4, label=f"Mediana: {np.median(vals):.4f}")
        ax.axvline(np.mean(vals), color=PALETTE["amber"] if color != PALETTE["amber"] else PALETTE["navy"],
                   linestyle=":", lw=1.6, label=f"Media: {np.mean(vals):.4f}")
        if log_y:
            ax.set_yscale("log")
            ax.set_ylabel("Frequenza (scala log)")
        else:
            ax.set_ylabel("Frequenza")
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8.0, frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig10_distribuzioni_centralita.png", capitolo=3, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 11: Confronto Top 15 aeroporti (Degree, Betweenness, PageRank, GPG)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    bar_specs = [
        ("degree_centrality", "(a) Top 15 — Degree centrality", PALETTE["navy"]),
        ("betweenness", "(b) Top 15 — Betweenness centrality", PALETTE["crimson"]),
        ("pagerank_weighted", "(c) Top 15 — PageRank pesato (α = 0,85)", PALETTE["amber"]),
        ("gpg_50", "(d) Top 15 — Geometric Potential Gain (δ = 0,50)", PALETTE["steel"]),
    ]
    for ax, (col, title, color) in zip(axes.flat, bar_specs):
        sub = df_global.sort_values(col, ascending=False).head(15).iloc[::-1]
        labels = [f"{r['iata']} ({r['city']})" for _, r in sub.iterrows()]
        bars = ax.barh(labels, sub[col].values, color=color, alpha=0.90, edgecolor="white")
        vmax = sub[col].max()
        for bar, v in zip(bars, sub[col].values):
            fmt = f"{v:.1f}" if col.startswith("gpg") else f"{v:.4f}"
            ax.text(v + vmax * 0.012, bar.get_y() + bar.get_height() / 2, fmt,
                    va="center", ha="left", fontsize=8.0, color=PALETTE["navy"], fontweight="bold")
        ax.set_xlim(0, vmax * 1.18)
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=8.8)

    plt.tight_layout()
    salva_figura(fig, "fig11_top15_centralita_confronto.png", capitolo=3, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 12: Sensibilità del Geometric Potential Gain (GPG) a delta
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # (a) Evoluzione della correlazione Spearman di GPG(delta) con Degree vs Closeness
    deltas_num = [0.25, 0.50, 0.75]
    corr_deg = [sum_global["gpg_delta_correlations"][f"gpg_{int(d*100):02d}"]["spearman_degree"] for d in deltas_num]
    corr_clo = [sum_global["gpg_delta_correlations"][f"gpg_{int(d*100):02d}"]["spearman_closeness"] for d in deltas_num]
    corr_eig = [sum_global["gpg_delta_correlations"][f"gpg_{int(d*100):02d}"]["spearman_eigenvector"] for d in deltas_num]
    corr_btw = [sum_global["gpg_delta_correlations"][f"gpg_{int(d*100):02d}"]["spearman_betweenness"] for d in deltas_num]

    axes[0].plot(deltas_num, corr_deg, "o-", color=PALETTE["navy"], lw=2.3, ms=8, label="Correlazione con Degree")
    axes[0].plot(deltas_num, corr_clo, "s-", color=PALETTE["teal"], lw=2.3, ms=8, label="Correlazione con Closeness")
    axes[0].plot(deltas_num, corr_eig, "^--", color=PALETTE["purple"], lw=1.9, ms=7, label="Correlazione con Eigenvector")
    axes[0].plot(deltas_num, corr_btw, "d:", color=PALETTE["crimson"], lw=1.9, ms=7, label="Correlazione con Betweenness")
    for x, yd, yc in zip(deltas_num, corr_deg, corr_clo):
        axes[0].annotate(f"{yd:.3f}", (x, yd), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=PALETTE["navy"], fontweight="bold")
        axes[0].annotate(f"{yc:.3f}", (x, yc), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=PALETTE["teal"], fontweight="bold")
    axes[0].set_xticks(deltas_num)
    axes[0].set_ylim(0.45, 1.04)
    axes[0].set_xlabel("Fattore di decadimento geometrico δ")
    axes[0].set_ylabel("Correlazione di rango di Spearman (ρ)")
    axes[0].set_title("(a) Transizione locale → globale del GPG al variare di δ")
    axes[0].legend(fontsize=8.3, loc="center right", frameon=True)

    # (b) Confronto posizione in classifica (rank) dei top 12 aeroporti al variare di delta
    top12_gpg = df_global.sort_values("gpg_50", ascending=False).head(12).copy()
    r25 = df_global["gpg_25"].rank(ascending=False)
    r50 = df_global["gpg_50"].rank(ascending=False)
    r75 = df_global["gpg_75"].rank(ascending=False)
    colors_bump = plt.cm.tab20(np.linspace(0, 1, 12))
    for i, (idx_row, row) in enumerate(top12_gpg.iterrows()):
        ranks = [r25.loc[idx_row], r50.loc[idx_row], r75.loc[idx_row]]
        axes[1].plot(deltas_num, ranks, "o-", lw=2.0, ms=6.5, color=colors_bump[i], label=row["iata"])
        axes[1].text(0.23, ranks[0], row["iata"], ha="right", va="center", fontsize=8.2, fontweight="bold", color=colors_bump[i])
        axes[1].text(0.77, ranks[2], f"{row['iata']} (#{int(ranks[2])})", ha="left", va="center", fontsize=8.2, fontweight="bold", color=colors_bump[i])
    axes[1].invert_yaxis()
    axes[1].set_xticks(deltas_num)
    axes[1].set_xlim(0.16, 0.90)
    axes[1].set_xlabel("Fattore di decadimento geometrico δ")
    axes[1].set_ylabel("Posizione in classifica globale (rank)")
    axes[1].set_title("(b) Stabilità del ranking dei Top 12 aeroporti per GPG")
    axes[1].grid(True, alpha=0.5)

    plt.tight_layout()
    salva_figura(fig, "fig12_gpg_sensibilita_delta.png", capitolo=3, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 13: Scatter Degree vs Betweenness (anomalie bridge) + Heatmap Spearman
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8))

    sub_pos = df_global[df_global["betweenness"] > 0].copy()
    sc = axes[0].scatter(
        sub_pos["degree"], sub_pos["betweenness"],
        c=sub_pos["gpg_50"], cmap="viridis", s=16 + sub_pos["degree"] * 0.45,
        alpha=0.78, edgecolors="white", linewidths=0.25,
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Grado del nodo k (scala log)")
    axes[0].set_ylabel("Betweenness centrality (scala log)")
    axes[0].set_title("(a) Degree vs Betweenness: identificazione dei bridge anomali")
    cb = plt.colorbar(sc, ax=axes[0], fraction=0.04, pad=0.02)
    cb.set_label("GPG (δ = 0,50)", fontsize=8.8)

    # Annota 7 nodi ben separati: top bridge assoluti + bridge anomali a medio/basso grado
    target_offsets = {
        "ANC": (-65, -2),
        "FRA": (-18, 12),
        "CDG": (-52, -20),
        "LAX": (-42, 11),
        "DXB": (8, -16),
        "BNE": (-68, -14),
        "PPT": (-62, 6),
        "FAI": (-60, 8),
    }
    for iata_code, (ox, oy) in target_offsets.items():
        match = df_global[df_global["iata"] == iata_code]
        if len(match) == 0:
            continue
        r = match.iloc[0]
        if r["betweenness"] <= 0:
            continue
        axes[0].annotate(
            f"{r['iata']} (k={int(r['degree'])})",
            xy=(r["degree"], r["betweenness"]),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=8.0, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["crimson"], lw=0.75, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8),
        )
    axes[0].set_ylim(1e-9, 0.32)

    # (b) Heatmap correlazione di Spearman tra le 6 centralità
    short_names = {
        "degree_centrality": "Degree",
        "closeness": "Closeness",
        "betweenness": "Betweenness",
        "eigenvector": "Eigenvector",
        "pagerank_weighted": "PageRank (w)",
        "gpg_50": "GPG (δ=0.5)",
    }
    cols_m = list(short_names.keys())
    mat = np.array([[sum_global["spearman_matrix"][c1][c2] for c2 in cols_m] for c1 in cols_m])
    sns.heatmap(
        mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.35, vmax=1.0,
        xticklabels=[short_names[c] for c in cols_m],
        yticklabels=[short_names[c] for c in cols_m],
        ax=axes[1], linewidths=0.8, linecolor="white", cbar_kws={"label": "Spearman ρ"},
    )
    axes[1].set_title("(b) Matrice di correlazione di Spearman tra le centralità")
    axes[1].tick_params(axis="x", rotation=28)

    plt.tight_layout()
    salva_figura(fig, "fig13_scatter_degree_vs_betweenness_anomalie.png", capitolo=3, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 14: Centralità sul sottografo italiano (stile diretto Networkx.pdf)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 11.2))
    pos_it = nx.kamada_kawai_layout(G_it_gcc)
    it_specs = [
        ("degree_centrality", "(a) Italia — Degree centrality", 0.05),
        ("closeness", "(b) Italia — Closeness centrality", 0.1),
        ("betweenness", "(c) Italia — Betweenness centrality", 0.01),
        ("gpg_50", "(d) Italia — Geometric Potential Gain (δ = 0,50)", 1.0),
    ]
    labels_it = {n: G_it_gcc.nodes[n]["iata"] for n in G_it_gcc.nodes()}
    for ax, (col, title, lth) in zip(axes.flat, it_specs):
        ax.set_facecolor("#F8FAFC")
        vals_map = dict(zip(df_italy["node"], df_italy[col]))
        nlist = list(G_it_gcc.nodes())
        vals_arr = np.array([vals_map[n] for n in nlist], dtype=float)
        vmin, vmax = float(vals_arr.min()), float(vals_arr.max())
        sizes = 180 + ((vals_arr - vmin) / (vmax - vmin + 1e-12)) * 520

        nx.draw_networkx_edges(G_it_gcc, pos_it, ax=ax, alpha=0.25, edge_color=PALETTE["slate"], width=0.9)
        nodes_art = nx.draw_networkx_nodes(
            G_it_gcc, pos_it, nodelist=nlist, node_size=sizes,
            node_color=vals_arr, cmap=plt.cm.plasma, edgecolors=PALETTE["navy"], linewidths=0.8, ax=ax,
        )
        if col == "betweenness":
            nodes_art.set_norm(mcolors.SymLogNorm(linthresh=lth, linscale=0.8, vmin=0, vmax=vmax))
        nx.draw_networkx_labels(
            G_it_gcc, pos_it, labels=labels_it, ax=ax,
            font_size=7.4, font_weight="bold", font_color="white",
        )
        cb = plt.colorbar(nodes_art, ax=ax, fraction=0.038, pad=0.02, shrink=0.82)
        cb.ax.tick_params(labelsize=8)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    salva_figura(fig, "fig14_centralita_sottografo_italia.png", capitolo=3, dpi=320)

    print("=== SCRIPT 03 COMPLETATO CON SUCCESSO ===")


if __name__ == "__main__":
    main()
