"""
Script 05 (Capitolo 5): Analisi avanzata — Resilienza (Network Disruption) e
Simulazione Epidemica SIR sulle rotte aeree globali.
Genera stats_ch5.json e le figure fig21..fig24.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from Parte_3_SNA.src.config import PALETTE, OUTPUTS_DIR
from Parte_3_SNA.src.data_loader import load_bundle, save_json
from Parte_3_SNA.src.advanced import run_resilience_experiments, run_sir_experiments
from Parte_3_SNA.src.plotting import salva_figura, draw_geo_network, get_geo_pos


def main():
    print("=== SCRIPT 05: RESILIENZA (NETWORK DISRUPTION) E SIMULAZIONE SIR ===")
    bundle = load_bundle()
    G_gcc_undir = bundle["G_gcc_undir"]
    cent_df = pd.read_csv(OUTPUTS_DIR / "centralities_global.csv")

    print("  -> 1) Simulazione di resilienza / Network Disruption (5 strategie + guasti casuali)...")
    res_disr = run_resilience_experiments(G_gcc_undir, cent_df, max_frac=0.10, n_random_trials=30)

    print("  -> 2) Simulazione epidemica SIR (superdiffusore vs periferia + quarantena mirata)...")
    res_sir = run_sir_experiments(G_gcc_undir, cent_df, beta_base=0.035, gamma=0.20, max_steps=80, n_trials=50)

    # Salva JSON compatto (omettendo le serie temporali lunghe solo se serve, ma qui sono solo ~80 punti quindi teniamo tutto!)
    stats_ch5 = {
        "resilience": {
            "n0": res_disr["n0"],
            "max_removed": res_disr["max_removed"],
            "eff_baseline": res_disr["eff_baseline"],
            "checkpoints": res_disr["checkpoints"],
            "robustness_index_0_10pct": res_disr["robustness_index_0_10pct"],
            "top15_betweenness_static_iata": [G_gcc_undir.nodes[n]["iata"] for n in res_disr["top32_betweenness_static"][:15]],
            "top15_betweenness_adaptive_iata": [G_gcc_undir.nodes[n]["iata"] for n in res_disr["top32_betweenness_adaptive"][:15]],
        },
        "sir": {
            "parameters": res_sir["parameters"],
            "experiment_a_summary": {
                k: {kk: vv for kk, vv in v.items() if not kk.endswith("_mean") or kk in ("peak_I_mean", "peak_time_mean", "final_R_mean")}
                for k, v in res_sir["experiment_a"].items()
            },
            "experiment_b_1pct_summary": {
                k: {kk: vv for kk, vv in v.items() if kk in ("peak_I_mean", "peak_I_pct", "peak_time_mean", "final_R_mean", "final_R_pct", "extinction_rate_pct")}
                for k, v in res_sir["experiment_b_1pct"].items()
            },
            "experiment_b_2pct_summary": {
                k: {kk: vv for kk, vv in v.items() if kk in ("peak_I_mean", "peak_I_pct", "peak_time_mean", "final_R_mean", "final_R_pct", "extinction_rate_pct")}
                for k, v in res_sir["experiment_b_2pct"].items()
            },
        },
    }
    save_json(stats_ch5, "stats_ch5.json")

    # -----------------------------------------------------------------
    # FIGURA 21: Curve di Network Disruption (Giant Component e Efficienza globale)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fracs = np.array(res_disr["eval_fracs_pct"])
    st = res_disr["strategies"]

    style_map = [
        ("betweenness_adaptive", "Betweenness (adattiva)", PALETTE["crimson"], "-", 2.5),
        ("betweenness_static", "Betweenness (statica)", "#F97316", "--", 2.0),
        ("degree_static", "Degree (hub)", PALETTE["navy"], "-", 2.1),
        ("gpg_50_static", "GPG (δ = 0,50)", PALETTE["purple"], "-.", 2.0),
        ("pagerank_static", "PageRank pesato", PALETTE["teal"], ":", 2.0),
    ]

    # (a) Frazione residua Giant Component
    for key, label, col, ls, lw in style_map:
        axes[0].plot(fracs, 100.0 * np.array(st[key]["gcc_frac"]), linestyle=ls, color=col, lw=lw, label=label)
    rf_m = 100.0 * np.array(st["random_failure"]["gcc_frac_mean"])
    rf_s = 100.0 * np.array(st["random_failure"]["gcc_frac_std"])
    axes[0].plot(fracs, rf_m, color=PALETTE["slate"], lw=2.2, linestyle="-", label="Guasti casuali (media ± σ)")
    axes[0].fill_between(fracs, rf_m - rf_s, rf_m + rf_s, color=PALETTE["slate"], alpha=0.18)
    axes[0].set_xlabel("Aeroporti rimossi (% della Giant Component)")
    axes[0].set_ylabel("Dimensione residua Giant Component (%)")
    axes[0].set_title("(a) Collasso della connettività globale (proprietà robust-yet-fragile)")
    axes[0].set_xlim(0, 10)
    axes[0].set_ylim(0, 103)
    axes[0].legend(fontsize=8.3, loc="lower left", frameon=True)

    # (b) Calo dell'efficienza globale relativa
    for key, label, col, ls, lw in style_map:
        axes[1].plot(fracs, 100.0 * np.array(st[key]["rel_efficiency"]), linestyle=ls, color=col, lw=lw, label=label)
    ef_m = 100.0 * np.array(st["random_failure"]["rel_efficiency_mean"])
    ef_s = 100.0 * np.array(st["random_failure"]["rel_efficiency_std"])
    axes[1].plot(fracs, ef_m, color=PALETTE["slate"], lw=2.2, linestyle="-", label="Guasti casuali (media ± σ)")
    axes[1].fill_between(fracs, ef_m - ef_s, ef_m + ef_s, color=PALETTE["slate"], alpha=0.18)
    axes[1].set_xlabel("Aeroporti rimossi (% della Giant Component)")
    axes[1].set_ylabel("Efficienza globale relativa (%)")
    axes[1].set_title("(b) Degrado dell'efficienza dei cammini minimi")
    axes[1].set_xlim(0, 10)
    axes[1].set_ylim(0, 103)
    axes[1].legend(fontsize=8.3, loc="lower left", frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig21_resilienza_disruption_curve.png", capitolo=5, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 22: Mappa dei nodi critici (top 2% = 64 bridge) e nodi disconnessi
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.set_facecolor("#F4F7FB")
    pos_g = get_geo_pos(G_gcc_undir)

    top64_btw = set(cent_df.sort_values("betweenness", ascending=False)["node"].head(64).tolist())
    G_after = G_gcc_undir.copy()
    G_after.remove_nodes_from(top64_btw)
    new_gcc = max(nx.connected_components(G_after), key=len)
    disconnected = set(G_after.nodes()) - new_gcc

    ax.scatter([pos_g[n][0] for n in new_gcc], [pos_g[n][1] for n in new_gcc],
               s=10, c="#94A3B8", alpha=0.55, edgecolors="none",
               label=f"Ancora connessi alla GCC ({len(new_gcc)} aeroporti)")
    ax.scatter([pos_g[n][0] for n in disconnected], [pos_g[n][1] for n in disconnected],
               s=26, c="#EA580C", alpha=0.92, edgecolors="white", lw=0.3, zorder=3,
               label=f"Isolati/frammentati ({len(disconnected)} aeroporti)")
    ax.scatter([pos_g[n][0] for n in top64_btw], [pos_g[n][1] for n in top64_btw],
               s=72, c=PALETTE["crimson"], marker="X", edgecolors=PALETTE["navy"], lw=0.6, zorder=5,
               label="Top 2% rimossi per Betweenness (64 bridge critici)")

    # Annota 10 tra i bridge critici rimossi
    top10_rem = cent_df.sort_values("betweenness", ascending=False)["node"].head(10).tolist()
    for n in top10_rem:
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

    # -----------------------------------------------------------------
    # FIGURA 23: Simulazione SIR — Superdiffusore vs Hub Italiano vs Periferico
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    t = np.arange(res_sir["parameters"]["max_steps"] + 1)
    ea = res_sir["experiment_a"]

    sir_specs = [
        ("superspreader_gpg", f"Superdiffusore #1 GPG ({ea['superspreader_gpg']['seed_info']['iata']})", PALETTE["crimson"]),
        ("hub_italy_fco", f"Hub nazionale ({ea['hub_italy_fco']['seed_info']['iata']})", PALETTE["steel"]),
        ("peripheral_node", f"Scalo periferico ({ea['peripheral_node']['seed_info']['iata']}, k=2)", PALETTE["teal"]),
    ]

    for key, label, col in sir_specs:
        im = np.array(ea[key]["I_mean"])
        isd = np.array(ea[key]["I_std"])
        rm = np.array(ea[key]["R_mean"])
        rsd = np.array(ea[key]["R_std"])
        axes[0].plot(t, im, color=col, lw=2.4, label=f"{label} (picco={ea[key]['peak_I_mean']:.0f}, t={ea[key]['peak_time_mean']:.1f})")
        axes[0].fill_between(t, np.maximum(0, im - isd), im + isd, color=col, alpha=0.15)
        axes[1].plot(t, 100.0 * rm / res_sir["parameters"]["n_nodes"], color=col, lw=2.4,
                     label=f"{label} (finale={ea[key]['final_R_pct']:.1f}%)")
        axes[1].fill_between(t, 100.0 * np.maximum(0, rm - rsd) / res_sir["parameters"]["n_nodes"],
                             100.0 * (rm + rsd) / res_sir["parameters"]["n_nodes"], color=col, alpha=0.14)

    axes[0].set_xlabel("Passo temporale t (giorni simulati)")
    axes[0].set_ylabel("Aeroporti infetti attivi I(t)")
    axes[0].set_title("(a) Dinamica del picco epidemico I(t) — media ± σ su 50 repliche")
    axes[0].legend(fontsize=8.2, frameon=True)

    axes[1].set_xlabel("Passo temporale t (giorni simulati)")
    axes[1].set_ylabel("Aeroporti cumulativamente colpiti R(t) (%)")
    axes[1].set_title("(b) Estensione cumulativa dell'epidemia R(t) sulla rete globale")
    axes[1].legend(fontsize=8.2, loc="lower right", frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig23_sir_superdiffusore_vs_periferia.png", capitolo=5, dpi=320)

    # -----------------------------------------------------------------
    # FIGURA 24: Contenimento epidemico SIR — Quarantena preventiva (top 1% e 2%)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    eb2 = res_sir["experiment_b_2pct"]
    q_specs = [
        ("no_intervention", "Nessun intervento", PALETTE["slate"], "--"),
        ("random_2pct", "Quarantena casuale (2% = 64 scali)", PALETTE["amber"], ":"),
        ("degree_2pct", "Quarantena mirata Degree (2%)", PALETTE["navy"], "-"),
        ("gpg_2pct", "Quarantena mirata GPG (2%)", PALETTE["purple"], "-."),
        ("betweenness_2pct", "Quarantena mirata Betweenness (2%)", PALETTE["teal"], "-"),
    ]
    for key, label, col, ls in q_specs:
        im = np.array(eb2[key]["I_mean"])
        axes[0].plot(t, im, color=col, linestyle=ls, lw=2.3, label=label)
    axes[0].set_xlabel("Passo temporale t (giorni simulati)")
    axes[0].set_ylabel("Aeroporti infetti attivi I(t)")
    axes[0].set_title("(a) Curva epidemica I(t) con chiusura preventiva del 2% degli aeroporti")
    axes[0].legend(fontsize=8.2, frameon=True)

    # (b) Confronto a barre di picco I_max (%) e infetti finali R_inf (%) per 1% e 2%
    cats = ["Nessun int.", "Casuale\n(2%)", "Degree\n(2%)", "GPG\n(2%)", "Betweenness\n(2%)"]
    keys_bar = ["no_intervention", "random_2pct", "degree_2pct", "gpg_2pct", "betweenness_2pct"]
    peaks_pct = [eb2[k]["peak_I_pct"] for k in keys_bar]
    finals_pct = [eb2[k]["final_R_pct"] for k in keys_bar]
    x_b = np.arange(len(cats))
    w = 0.36
    b1 = axes[1].bar(x_b - w / 2, peaks_pct, width=w, color=PALETTE["crimson"], alpha=0.88, label="Picco infetti attivi I_max (%)")
    b2 = axes[1].bar(x_b + w / 2, finals_pct, width=w, color=PALETTE["navy"], alpha=0.90, label="Estensione finale R_∞ (%)")
    for bar, v in zip(b1, peaks_pct):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["crimson"])
    for bar, v in zip(b2, finals_pct):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["navy"])
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(cats, fontsize=8.8)
    axes[1].set_ylabel("Quota della rete globale (%)")
    axes[1].set_ylim(0, max(finals_pct) * 1.18)
    axes[1].set_title("(b) Impatto quantitativo delle strategie di quarantena mirata")
    axes[1].legend(fontsize=8.4, loc="upper right", frameon=True)

    plt.tight_layout()
    salva_figura(fig, "fig24_sir_quarantena_mirata.png", capitolo=5, dpi=320)

    print("=== SCRIPT 05 COMPLETATO CON SUCCESSO ===")


if __name__ == "__main__":
    main()
