"""
Script 02 (Capitolo 2): Analisi esplorativa e proprietà globali sulle 3 scale,
verifica empirica Power-Law / CCDF / Pareto / Paradosso dell'amicizia,
confronto Europa Legacy (Lufthansa) vs Low-Cost (Ryanair) e layout topologici (Italia).
Genera stats_ch2.json e le figure fig04..fig08.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from Parte_3_SNA.src.config import PALETTE, RANDOM_SEED
from Parte_3_SNA.src.data_loader import load_bundle, save_json
from Parte_3_SNA.src.metrics import compute_basic_metrics, analyze_powerlaw_and_pareto
from Parte_3_SNA.src.plotting import salva_figura, draw_geo_network, get_geo_pos


def main():
    print("=== SCRIPT 02: ANALISI ESPLORATIVA E PROPRIETÀ GLOBALI ===")
    bundle = load_bundle()

    G_dir = bundle["G_dir"]
    G_undir = bundle["G_undir"]
    G_eu_dir = bundle["G_eu_dir"]
    G_eu_undir = bundle["G_eu_undir"]
    G_it_dir = bundle["G_it_dir"]
    G_it_undir = bundle["G_it_undir"]
    G_it_gcc = bundle["G_it_gcc"]
    airlines_eu = bundle["airlines_eu"]

    print("  -> Calcolo metriche globali (Globale, Europa, Italia)...")
    m_global = compute_basic_metrics(G_dir, G_undir, compute_connectivity=False)
    m_europe = compute_basic_metrics(G_eu_dir, G_eu_undir, compute_connectivity=False)
    m_italy = compute_basic_metrics(G_it_dir, G_it_undir, compute_connectivity=True)

    # Analisi compagnie europee: Ryanair (FR) vs Lufthansa (LH) vs Air France (AF)
    airline_stats = {}
    for code, Ga in airlines_eu.items():
        gcc_nodes = max(nx.connected_components(Ga), key=len)
        Ga_gcc = Ga.subgraph(gcc_nodes)
        degs = [d for _, d in Ga.degree()]
        top5 = sorted(Ga.degree(), key=lambda x: x[1], reverse=True)[:5]
        # Indice di concentrazione top-2 hub (quota di archi incidenti ai 2 hub principali)
        top2_nodes = {u for u, _ in top5[:2]}
        edges_via_top2 = sum(1 for u, v in Ga.edges() if u in top2_nodes or v in top2_nodes)
        airline_stats[code] = {
            "name": Ga.name,
            "nodes": Ga.number_of_nodes(),
            "edges": Ga.number_of_edges(),
            "density": round(float(nx.density(Ga)), 4),
            "degree_mean": round(float(np.mean(degs)), 2),
            "degree_max": int(np.max(degs)),
            "avg_clustering": round(float(nx.average_clustering(Ga)), 4),
            "diameter_gcc": int(nx.diameter(Ga_gcc)),
            "avg_path_gcc": round(float(nx.average_shortest_path_length(Ga_gcc)), 3),
            "pct_edges_touching_top2_hubs": round(100.0 * edges_via_top2 / max(1, Ga.number_of_edges()), 2),
            "top5_hubs": [
                {"iata": Ga.nodes[u]["iata"], "city": Ga.nodes[u]["city"], "degree": int(d)}
                for u, d in top5
            ],
        }

    # Analisi Power-Law, Pareto e Paradosso dell'amicizia sul grafo globale
    print("  -> Analisi Power-Law, CCDF, Pareto e Paradosso dell'amicizia...")
    pl = analyze_powerlaw_and_pareto(G_undir, xmin=10)

    # Dettaglio dei 2 aeroporti isolati nel sottografo domestico italiano
    it_isolates = [
        {"iata": G_it_undir.nodes[n]["iata"], "name": G_it_undir.nodes[n]["name"], "city": G_it_undir.nodes[n]["city"],
         "global_degree": int(G_undir.degree(n))}
        for n in nx.isolates(G_it_undir)
    ]

    # Salvataggio JSON (senza array lunghissimi non necessari, mantenendo tutte le statistiche)
    pl_summary = {k: v for k, v in pl.items() if k not in ("unique_k", "ccdf", "pareto_x_pct", "pareto_y_pct")}
    stats_ch2 = {
        "global": m_global,
        "europe": m_europe,
        "italy": m_italy,
        "italy_domestic_isolates": it_isolates,
        "airlines_eu_comparison": airline_stats,
        "powerlaw_and_pareto": pl_summary,
    }
    save_json(stats_ch2, "stats_ch2.json")

    # -----------------------------------------------------------------
    # FIGURA 4: Distribuzione dei gradi, Paradosso dell'amicizia e CCDF Power-Law
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    degs = np.array([d for _, d in G_undir.degree() if d > 0], dtype=float)
    fp = pl["friendship_paradox"]

    axes[0].hist(degs, bins=55, color=PALETTE["steel"], edgecolor="white", alpha=0.88)
    axes[0].axvline(fp["mean_degree"], color=PALETTE["navy"], linestyle="--", lw=2.0,
                    label=f"Grado medio E[k] = {fp['mean_degree']:.2f}")
    axes[0].axvline(fp["expected_neighbor_degree_edge_weighted"], color=PALETTE["crimson"], linestyle="-.", lw=2.0,
                    label=f"Grado medio vicini = {fp['expected_neighbor_degree_edge_weighted']:.1f}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Grado del nodo k (destinazioni uniche)")
    axes[0].set_ylabel("Numero di aeroporti (scala log)")
    axes[0].set_title("(a) Distribuzione dei gradi e paradosso dell'amicizia")
    axes[0].legend(fontsize=9, frameon=True)
    axes[0].text(
        0.96, 0.72,
        f"Il {fp['pct_nodes_experiencing_paradox']:.1f}% degli aeroporti\nha grado inferiore alla media\ndei propri vicini diretti",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["light_bg"], ec=PALETTE["navy"], lw=0.8),
    )

    uk = np.array(pl["unique_k"])
    ccdf = np.array(pl["ccdf"])
    axes[1].loglog(uk, ccdf, "o", markersize=4.5, color=PALETTE["navy"], alpha=0.82, label="CCDF empirica P(K >= k)")
    x_fit = np.logspace(np.log10(pl["xmin"]), np.log10(uk.max()), 100)
    y_fit = 10 ** (pl["ccdf_fit_intercept"] + pl["ccdf_fit_slope"] * np.log10(x_fit))
    axes[1].loglog(
        x_fit, y_fit, "--", color=PALETTE["crimson"], lw=2.2,
        label=f"Fit power-law (k >= {pl['xmin']}): γ_MLE = {pl['gamma_mle']:.2f} (R² = {pl['r2_ccdf_loglog']:.3f})",
    )
    axes[1].axvline(pl["xmin"], color=PALETTE["amber"], linestyle=":", lw=1.4, label=f"Soglia coda x_min = {pl['xmin']}")
    axes[1].set_xlabel("Grado k (scala logaritmica)")
    axes[1].set_ylabel("CCDF  P(K >= k) (scala logaritmica)")
    axes[1].set_title("(b) Funzione di sopravvivenza (CCDF) in scala log-log")
    axes[1].legend(fontsize=8.5, frameon=True, loc="lower left")

    plt.tight_layout()
    salva_figura(fig, "fig04_distribuzione_gradi_powerlaw_ccdf.png", capitolo=2, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 5: Curva di Pareto / concentrazione hub (regola 80/20)
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    px = np.array(pl["pareto_x_pct"])
    py = np.array(pl["pareto_y_pct"])

    ax.plot(px, py, color=PALETTE["navy"], lw=2.6, label="Curva di concentrazione OpenFlights")
    ax.plot([0, 100], [0, 100], "--", color=PALETTE["slate"], lw=1.3, alpha=0.75, label="Distribuzione perfettamente uniforme")
    ax.fill_between(px, py, px, color=PALETTE["sky"], alpha=0.18)

    # Evidenzia 20% degli aeroporti e soglia 80% delle connessioni
    sh20 = pl["pareto_shares_pct"]["top_20pct"]
    pct80 = pl["pct_nodes_for_80pct_edges"]
    ax.scatter([20.0], [sh20], color=PALETTE["crimson"], s=70, zorder=5)
    ax.vlines(20.0, 0, sh20, colors=PALETTE["crimson"], linestyles=":", lw=1.5)
    ax.hlines(sh20, 0, 20.0, colors=PALETTE["crimson"], linestyles=":", lw=1.5)
    ax.annotate(
        f"Top 20% aeroporti\ndetiene il {sh20:.1f}% delle connessioni",
        xy=(20.0, sh20), xytext=(33, sh20 - 10),
        fontsize=9.2, fontweight="bold", color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["crimson"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
    )

    ax.scatter([pct80], [80.0], color=PALETTE["amber"], s=70, zorder=5)
    ax.annotate(
        f"L'80% delle connessioni passa\ndal solo {pct80:.1f}% degli aeroporti",
        xy=(pct80, 80.0), xytext=(pct80 + 14, 62),
        fontsize=9.0, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=PALETTE["amber"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2),
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Percentuale cumulata degli aeroporti (ordinati per grado decrescente, %)")
    ax.set_ylabel("Percentuale cumulata delle connessioni (archi, %)")
    ax.set_title("Concentrazione strutturale di Pareto nella rete aerea mondiale")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    salva_figura(fig, "fig05_curva_pareto_concentrazione.png", capitolo=2, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 6: Confronto Europa Legacy (Lufthansa LH) vs Low-Cost (Ryanair FR)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    G_lh = airlines_eu["LH"]
    G_fr = airlines_eu["FR"]

    lh_deg = dict(G_lh.degree())
    lh_top = [n for n, _ in sorted(lh_deg.items(), key=lambda x: x[1], reverse=True)[:5]]
    draw_geo_network(
        axes[0], G_lh, node_values=lh_deg, cmap_name="plasma", use_symlog=True, linthresh=3,
        edge_alpha=0.28, edge_color="#FBBF24", edge_lw=0.75,
        node_size_range=(18.0, 220.0), annotate_nodes=lh_top,
        xlim=(-14, 34), ylim=(35, 67), dark_bg=True,
        title=f"Modello hub-and-spoke: Lufthansa (LH)\n{airline_stats['LH']['nodes']} aeroporti, {airline_stats['LH']['edges']} rotte | {airline_stats['LH']['pct_edges_touching_top2_hubs']:.1f}% via top 2 hub",
        cbar_label="Grado nella rete LH",
    )

    fr_deg = dict(G_fr.degree())
    fr_top = [n for n, _ in sorted(fr_deg.items(), key=lambda x: x[1], reverse=True)[:6]]
    draw_geo_network(
        axes[1], G_fr, node_values=fr_deg, cmap_name="plasma", use_symlog=True, linthresh=5,
        edge_alpha=0.16, edge_color="#60A5FA", edge_lw=0.55,
        node_size_range=(16.0, 200.0), annotate_nodes=fr_top,
        xlim=(-14, 34), ylim=(35, 67), dark_bg=True,
        title=f"Modello point-to-point: Ryanair (FR)\n{airline_stats['FR']['nodes']} aeroporti, {airline_stats['FR']['edges']} rotte | {airline_stats['FR']['pct_edges_touching_top2_hubs']:.1f}% via top 2 basi",
        cbar_label="Grado nella rete FR",
    )

    plt.tight_layout()
    salva_figura(fig, "fig06_mappa_europa_legacy_vs_lowcost.png", capitolo=2, dpi=300)

    # -----------------------------------------------------------------
    # FIGURA 7: Sottografo Italia — Layout geografico vs Spring layout (etichette IATA)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4))

    # Pannello sinistro: geografico completo (36 nodi inclusi isolati domestici)
    ax_geo = axes[0]
    ax_geo.set_facecolor("#F8FAFC")
    pos_geo = get_geo_pos(G_it_undir)
    degs_it = dict(G_it_undir.degree())
    vals_it = np.array([degs_it[n] for n in G_it_undir.nodes()], dtype=float)
    sizes_it = 75 + vals_it * 18

    nx.draw_networkx_edges(G_it_undir, pos_geo, ax=ax_geo, alpha=0.30, edge_color=PALETTE["steel"], width=1.0)
    sc1 = nx.draw_networkx_nodes(
        G_it_undir, pos_geo, ax=ax_geo, node_size=sizes_it,
        node_color=vals_it, cmap=plt.cm.viridis, edgecolors=PALETTE["navy"], linewidths=0.8,
    )
    labels_it = {n: G_it_undir.nodes[n]["iata"] for n in G_it_undir.nodes()}
    # Etichette con leggero offset verticale per chiarezza
    pos_geo_lbl = {n: (x, y + 0.22) for n, (x, y) in pos_geo.items()}
    nx.draw_networkx_labels(G_it_undir, pos_geo_lbl, labels=labels_it, ax=ax_geo, font_size=7.5, font_weight="bold", font_color=PALETTE["navy"])
    ax_geo.set_xlim(6.5, 19.0)
    ax_geo.set_ylim(35.1, 47.4)
    ax_geo.set_xlabel("Longitudine (°)")
    ax_geo.set_ylabel("Latitudine (°)")
    ax_geo.set_title("(a) Layout geografico reale (36 aeroporti italiani)")
    ax_geo.grid(True, alpha=0.45)

    # Pannello destro: spring_layout sulla componente connessa (34 nodi)
    ax_sp = axes[1]
    ax_sp.set_facecolor("#F8FAFC")
    pos_sp = nx.spring_layout(G_it_gcc, seed=RANDOM_SEED, k=0.72, iterations=120)
    degs_gcc = np.array([G_it_gcc.degree(n) for n in G_it_gcc.nodes()], dtype=float)
    sizes_gcc = 95 + degs_gcc * 22
    nx.draw_networkx_edges(G_it_gcc, pos_sp, ax=ax_sp, alpha=0.25, edge_color=PALETTE["slate"], width=0.9)
    sc2 = nx.draw_networkx_nodes(
        G_it_gcc, pos_sp, ax=ax_sp, node_size=sizes_gcc,
        node_color=degs_gcc, cmap=plt.cm.viridis, edgecolors=PALETTE["navy"], linewidths=0.8,
    )
    labels_gcc = {n: G_it_gcc.nodes[n]["iata"] for n in G_it_gcc.nodes()}
    nx.draw_networkx_labels(G_it_gcc, pos_sp, labels=labels_gcc, ax=ax_sp, font_size=7.5, font_weight="bold", font_color="white")
    cb = plt.colorbar(sc2, ax=ax_sp, fraction=0.04, pad=0.02, shrink=0.82)
    cb.set_label("Grado domestico", fontsize=9)
    ax_sp.set_title("(b) Layout topologico spring (componente connessa, 34 nodi)")
    ax_sp.axis("off")

    plt.tight_layout()
    salva_figura(fig, "fig07_sottografo_italia_geo_vs_spring.png", capitolo=2, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 8: Distribuzione delle eccentricità (Centro, Raggio, Diametro, Periferia)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    for ax_e, m_dict, label_g in [
        (axes[0], m_global, "Rete Globale (Giant Component, 3.188 nodi)"),
        (axes[1], m_italy, "Sottografo Italiano (Giant Component, 34 nodi)"),
    ]:
        edist = m_dict["eccentricity_dist"]
        ks = sorted(int(k) for k in edist.keys())
        vs = [edist[k] for k in ks]
        colors = [
            PALETTE["teal"] if k == m_dict["radius_gcc"]
            else (PALETTE["crimson"] if k == m_dict["diameter_gcc"] else PALETTE["steel"])
            for k in ks
        ]
        bars = ax_e.bar(ks, vs, color=colors, edgecolor="white", width=0.68)
        for bar, v in zip(bars, vs):
            ax_e.text(bar.get_x() + bar.get_width() / 2, v + max(vs) * 0.015, str(v),
                      ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
        ax_e.set_xticks(ks)
        ax_e.set_xlabel("Eccentricità del nodo (numero massimo di scali)")
        ax_e.set_ylabel("Numero di aeroporti")
        ax_e.set_title(f"{label_g}\nRaggio = {m_dict['radius_gcc']} (verde) | Diametro = {m_dict['diameter_gcc']} (rosso)")
        ax_e.set_ylim(0, max(vs) * 1.16)

    plt.tight_layout()
    salva_figura(fig, "fig08_eccentricita_centro_periferia.png", capitolo=2, dpi=320)

    print("=== SCRIPT 02 COMPLETATO CON SUCCESSO ===")


if __name__ == "__main__":
    main()
