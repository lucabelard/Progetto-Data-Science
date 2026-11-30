"""
Script 01 (Capitolo 1): ETL del dataset OpenFlights, audit di qualità dati,
costruzione dei grafi sulle 3 scale (Globale, Europa, Italia), generazione logo copertina
e figure introduttive (fig01, fig02, fig03).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib.pyplot as plt

from Parte_3_SNA.src.config import PALETTE, REGION_COLORS
from Parte_3_SNA.src.data_loader import (
    load_raw_tables, clean_edges, build_graphs, save_bundle, save_json,
)
from Parte_3_SNA.src.plotting import (
    salva_figura, draw_geo_network, genera_logo_copertina,
)


def main():
    print("=== SCRIPT 01: ETL E COSTRUZIONE GRAFI OPENFLIGHTS ===")
    nodes, edges_raw = load_raw_tables()
    edges_clean, audit = clean_edges(edges_raw)
    bundle = build_graphs(nodes, edges_clean)

    G_dir = bundle["G_dir"]
    G_undir = bundle["G_undir"]
    G_eu_undir = bundle["G_eu_undir"]
    G_it_undir = bundle["G_it_undir"]
    agg = bundle["agg_edges"]

    # Salvataggio grafi processati
    save_bundle(bundle)
    genera_logo_copertina(G_undir)

    # Statistiche di dominio per il Capitolo 1
    region_counts = nodes["macro_region"].value_counts().to_dict()
    top10_countries = nodes["country"].value_counts().head(10).to_dict()
    top10_airlines_all = edges_clean["airline"].value_counts().head(10).to_dict()
    top10_airlines_direct = edges_clean[edges_clean["codeshare"] == 0]["airline"].value_counts().head(10).to_dict()

    self_loop_details = nodes[nodes["index"].isin(audit["self_loop_nodes"])][
        ["index", "iata" if "iata" in nodes.columns else "IATA/FAA", "name", "city", "country"]
    ].to_dict("records")

    dist_series = agg["distance"]
    stats_ch1 = {
        "nodes_total": int(len(nodes)),
        "countries_total": int(nodes["country"].nunique()),
        "macro_region_airports": {k: int(v) for k, v in region_counts.items()},
        "top10_countries": {k: int(v) for k, v in top10_countries.items()},
        "top10_airlines_all": {k: int(v) for k, v in top10_airlines_all.items()},
        "top10_airlines_direct": {k: int(v) for k, v in top10_airlines_direct.items()},
        "edge_audit": audit,
        "self_loop_details": self_loop_details,
        "graphs_summary": {
            "global_dir": {"nodes": G_dir.number_of_nodes(), "edges": G_dir.number_of_edges()},
            "global_undir": {"nodes": G_undir.number_of_nodes(), "edges": G_undir.number_of_edges()},
            "global_gcc_undir": {"nodes": bundle["G_gcc_undir"].number_of_nodes(), "edges": bundle["G_gcc_undir"].number_of_edges()},
            "global_scc_dir": {"nodes": bundle["G_scc_dir"].number_of_nodes(), "edges": bundle["G_scc_dir"].number_of_edges()},
            "europe_dir": {"nodes": bundle["G_eu_dir"].number_of_nodes(), "edges": bundle["G_eu_dir"].number_of_edges()},
            "europe_undir": {"nodes": G_eu_undir.number_of_nodes(), "edges": G_eu_undir.number_of_edges()},
            "europe_gcc": {"nodes": bundle["G_eu_gcc"].number_of_nodes(), "edges": bundle["G_eu_gcc"].number_of_edges()},
            "italy_dir": {"nodes": bundle["G_it_dir"].number_of_nodes(), "edges": bundle["G_it_dir"].number_of_edges()},
            "italy_undir": {"nodes": G_it_undir.number_of_nodes(), "edges": G_it_undir.number_of_edges()},
            "italy_gcc": {"nodes": bundle["G_it_gcc"].number_of_nodes(), "edges": bundle["G_it_gcc"].number_of_edges()},
        },
        "weight_stats_directed": {
            "weight_direct_mean": round(float(agg["weight"].mean()), 3),
            "weight_direct_median": float(agg["weight"].median()),
            "weight_direct_max": int(agg["weight"].max()),
            "weight_total_mean": round(float(agg["weight_total"].mean()), 3),
            "weight_total_median": float(agg["weight_total"].median()),
            "weight_total_max": int(agg["weight_total"].max()),
            "top5_busiest_directed_corridors": [
                {
                    "src": G_dir.nodes[int(r["source"])]["iata"],
                    "src_city": G_dir.nodes[int(r["source"])]["city"],
                    "dst": G_dir.nodes[int(r["target"])]["iata"],
                    "dst_city": G_dir.nodes[int(r["target"])]["city"],
                    "weight_direct": int(r["weight"]),
                    "weight_total": int(r["weight_total"]),
                    "distance_km": round(float(r["distance"]), 1),
                }
                for _, r in agg.sort_values("weight", ascending=False).head(5).iterrows()
            ],
        },
        "distance_stats_km": {
            "mean": round(float(dist_series.mean()), 1),
            "median": round(float(dist_series.median()), 1),
            "std": round(float(dist_series.std()), 1),
            "min": round(float(dist_series.min()), 1),
            "max": round(float(dist_series.max()), 1),
            "p95": round(float(dist_series.quantile(0.95)), 1),
        },
    }
    save_json(stats_ch1, "stats_ch1.json")

    # -----------------------------------------------------------------
    # FIGURA 1: Mappa geografica della rete aerea globale OpenFlights
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    deg_map = dict(G_undir.degree())
    # Annotiamo 12 super-hub ben distribuiti geograficamente per zero sovrapposizioni
    annotate_iata = ["ORD", "LAX", "MIA", "GRU", "LHR", "FRA", "IST", "DXB", "JNB", "PEK", "SIN", "SYD"]
    iata_to_node = {d["iata"]: n for n, d in G_undir.nodes(data=True)}
    ann_nodes = [iata_to_node[c] for c in annotate_iata if c in iata_to_node]

    draw_geo_network(
        ax, G_undir, node_values=deg_map, cmap_name="plasma", use_symlog=True, linthresh=10,
        edge_alpha=0.055, edge_color="#60A5FA", edge_lw=0.35, max_edges_draw=12000,
        node_size_range=(5.0, 145.0), annotate_nodes=ann_nodes,
        dark_bg=True,
        title=f"Rete mondiale OpenFlights ({G_undir.number_of_nodes():,} aeroporti, {G_undir.number_of_edges():,} collegamenti bidirezionali)".replace(",", "."),
        cbar_label="Grado del nodo (destinazioni uniche)",
    )
    salva_figura(fig, "fig01_mappa_rete_globale.png", capitolo=1, dpi=300)

    # -----------------------------------------------------------------
    # FIGURA 2: Audit dei pesi (operativo vs codeshare), distanze e top compagnie
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

    # (a) Confronto peso operativo depurato vs peso totale inclusi codeshare
    w_dir_vals = agg["weight"].value_counts().sort_index()
    w_tot_vals = agg["weight_total"].value_counts().sort_index()
    max_x = 12
    xs = np.arange(1, max_x + 1)
    y_op = [int(w_dir_vals.get(x, 0)) for x in xs]
    y_tot = [int(w_tot_vals.get(x, 0)) for x in xs]
    width = 0.38
    axes[0].bar(xs - width / 2, y_op, width=width, color=PALETTE["navy"], label="Peso operativo (depurato)")
    axes[0].bar(xs + width / 2, y_tot, width=width, color=PALETTE["sky"], alpha=0.88, label="Peso totale (con codeshare)")
    axes[0].set_yscale("log")
    axes[0].set_xticks(xs)
    axes[0].set_xlabel("Numero di compagnie/rotte per arco diretto")
    axes[0].set_ylabel("Frequenza archi (scala log)")
    axes[0].set_title("(a) Effetto dei codeshare sul peso")
    axes[0].legend(fontsize=8.2, frameon=True)

    # (b) Distribuzione delle distanze di volo (km)
    axes[1].hist(dist_series, bins=45, color=PALETTE["steel"], edgecolor="white", alpha=0.88)
    axes[1].axvline(dist_series.median(), color=PALETTE["amber"], linestyle="--", lw=1.8,
                    label=f"Mediana: {dist_series.median():.0f} km")
    axes[1].axvline(dist_series.mean(), color=PALETTE["crimson"], linestyle=":", lw=1.8,
                    label=f"Media: {dist_series.mean():.0f} km")
    axes[1].set_xlabel("Distanza geografica della tratta (km)")
    axes[1].set_ylabel("Numero di collegamenti diretti")
    axes[1].set_title("(b) Distribuzione distanze delle tratte")
    axes[1].legend(fontsize=8.5, frameon=True)

    # (c) Top 10 compagnie aeree (rotte dirette vs codeshare)
    top_air_codes = list(top10_airlines_all.keys())[:10]
    direct_cnts = [int(((edges_clean["airline"] == c) & (edges_clean["codeshare"] == 0)).sum()) for c in top_air_codes]
    cs_cnts = [int(((edges_clean["airline"] == c) & (edges_clean["codeshare"] == 1)).sum()) for c in top_air_codes]
    y_pos = np.arange(len(top_air_codes))[::-1]
    axes[2].barh(y_pos, direct_cnts, color=PALETTE["navy"], label="Operate direttamente")
    axes[2].barh(y_pos, cs_cnts, left=direct_cnts, color=PALETTE["amber"], alpha=0.85, label="Codeshare")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(top_air_codes, fontweight="bold")
    axes[2].set_xlabel("Numero di tratte nel dataset")
    axes[2].set_title("(c) Top 10 compagnie (codice IATA)")
    axes[2].legend(fontsize=8.2, loc="lower right", frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig02_distribuzione_pesi_e_codeshare.png", capitolo=1, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 3: Vista sinottica delle 3 scale di analisi (Globale, Europa, Italia)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Globale (colorato per macro-regione su sfondo chiaro)
    ax0 = axes[0]
    ax0.set_facecolor("#F4F7FB")
    for reg, col in REGION_COLORS.items():
        rnodes = [n for n, d in G_undir.nodes(data=True) if d["macro_region"] == reg]
        ax0.scatter(
            [G_undir.nodes[n]["lon"] for n in rnodes],
            [G_undir.nodes[n]["lat"] for n in rnodes],
            s=9, c=col, alpha=0.88, label=reg, edgecolors="white", linewidths=0.2,
        )
    ax0.set_xlim(-175, 180)
    ax0.set_ylim(-60, 78)
    ax0.set_title(f"Scala 1: Globale ({G_undir.number_of_nodes()} nodi)")
    ax0.set_xlabel("Longitudine (°)")
    ax0.set_ylabel("Latitudine (°)")
    ax0.grid(True, color="#CBD5E1", alpha=0.65, lw=0.6, linestyle="--")
    ax0.legend(fontsize=6.8, loc="lower left", ncol=2, framealpha=0.92, facecolor="white", edgecolor=PALETTE["grid"])

    # Europa
    eu_deg = dict(G_eu_undir.degree())
    eu_ann = [iata_to_node[c] for c in ["LHR", "AMS", "FRA", "CDG", "MAD", "FCO", "ATH", "ARN"] if c in iata_to_node]
    draw_geo_network(
        axes[1], G_eu_undir, node_values=eu_deg, cmap_name="plasma", use_symlog=True, linthresh=5,
        edge_alpha=0.09, edge_color="#60A5FA", edge_lw=0.4,
        node_size_range=(8.0, 120.0), annotate_nodes=eu_ann,
        xlim=(-25, 38), ylim=(34, 71), dark_bg=True,
        title=f"Scala 2: Europa ({G_eu_undir.number_of_nodes()} nodi)",
        add_colorbar=False,
    )

    # Italia
    it_deg = dict(G_it_undir.degree())
    it_ann = [iata_to_node[c] for c in ["FCO", "MXP", "BGY", "VCE", "BLQ", "NAP", "CTA", "PMO", "CAG", "AOI"] if c in iata_to_node]
    draw_geo_network(
        axes[2], G_it_undir, node_values=it_deg, cmap_name="plasma", use_symlog=False,
        edge_alpha=0.35, edge_color="#60A5FA", edge_lw=0.85,
        node_size_range=(22.0, 165.0), annotate_nodes=it_ann,
        xlim=(6.3, 19.2), ylim=(35.1, 47.4), dark_bg=True,
        title=f"Scala 3: Italia ({G_it_undir.number_of_nodes()} nodi)",
        add_colorbar=False,
    )

    plt.tight_layout()
    salva_figura(fig, "fig03_confronto_tre_scale.png", capitolo=1, dpi=300)

    print("=== SCRIPT 01 COMPLETATO CON SUCCESSO ===")


if __name__ == "__main__":
    main()
