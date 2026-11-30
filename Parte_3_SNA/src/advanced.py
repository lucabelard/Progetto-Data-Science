"""
Estensione avanzata (Capitolo 5):
1. Analisi di Resilienza / Network Disruption (attacchi mirati per Betweenness, Degree, GPG, PageRank vs guasti casuali)
2. Simulazione Epidemica SIR su rete aerea reale (superdiffusore vs periferia + quarantena mirata top 1%)
"""

from typing import Dict, Any, List

import numpy as np
import networkx as nx
from scipy.sparse.csgraph import shortest_path

from .config import RANDOM_SEED


def _sampled_global_efficiency(G: nx.Graph, sample_nodes: List[int]) -> float:
    """
    Calcola l'efficienza globale di Latora-Marchiori su un campione fisso di sorgenti
    presenti in G tramite SciPy csgraph (C-compiled, ~50x più veloce).
    """
    n = G.number_of_nodes()
    if n <= 1:
        return 0.0
    nodes = list(G.nodes())
    idx_map = {u: i for i, u in enumerate(nodes)}
    valid_idx = [idx_map[u] for u in sample_nodes if u in idx_map]
    if not valid_idx:
        return 0.0
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight=None, format="csr")
    dists = shortest_path(A, directed=False, unweighted=True, indices=valid_idx)
    valid = (dists > 0) & np.isfinite(dists)
    inv_sum = np.where(valid, 1.0 / np.where(valid, dists, 1.0), 0.0).sum()
    return float(inv_sum / (len(valid_idx) * (n - 1)))


def run_resilience_experiments(
    G_gcc_undir: nx.Graph,
    centrality_df,
    max_frac: float = 0.10,
    n_random_trials: int = 30,
) -> Dict[str, Any]:
    """
    Simula la rimozione progressiva fino a max_frac (10%) degli aeroporti secondo 5 strategie:
    - betweenness_static
    - betweenness_adaptive (ricalcolo periodico approssimato Brandes k=250 ogni 5 rimozioni sui top 100 nodi)
    - degree_static
    - gpg_50_static
    - pagerank_static
    - random_failure (media e std su n_random_trials repliche)
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n0 = G_gcc_undir.number_of_nodes()
    max_removed = int(round(n0 * max_frac))

    # Griglia di passi densa all'inizio (ogni 4 nodi fino a 40, poi ogni 16 fino a max_removed)
    eval_steps = sorted(set(
        [0]
        + list(range(4, min(44, max_removed + 1), 4))
        + list(range(48, max_removed + 1, 16))
        + [max_removed]
    ))

    # Campione fisso di 200 nodi per il calcolo dell'efficienza globale (riproducibile)
    all_nodes = list(G_gcc_undir.nodes())
    sample_eff_nodes = rng.choice(all_nodes, size=min(200, n0), replace=False).tolist()
    eff_baseline = _sampled_global_efficiency(G_gcc_undir, sample_eff_nodes)

    rankings = {
        "betweenness_static": centrality_df.sort_values("betweenness", ascending=False)["node"].tolist(),
        "degree_static": centrality_df.sort_values("degree_centrality", ascending=False)["node"].tolist(),
        "gpg_50_static": centrality_df.sort_values("gpg_50", ascending=False)["node"].tolist(),
        "pagerank_static": centrality_df.sort_values("pagerank_weighted", ascending=False)["node"].tolist(),
    }

    def _simulate_order(order: List[int]) -> Dict[str, Any]:
        G_work = G_gcc_undir.copy()
        gcc_fracs = []
        n_comps = []
        eff_rel = []
        removed_so_far = 0
        eval_set = set(eval_steps)

        # Step 0
        gcc_fracs.append(1.0)
        n_comps.append(1)
        eff_rel.append(1.0)

        for idx, node in enumerate(order[:max_removed], start=1):
            if node in G_work:
                G_work.remove_node(node)
            removed_so_far = idx
            if removed_so_far in eval_set:
                comps = list(nx.connected_components(G_work))
                max_c = max((len(c) for c in comps), default=0)
                gcc_fracs.append(round(max_c / n0, 5))
                n_comps.append(int(len(comps)))
                eff_now = _sampled_global_efficiency(G_work, sample_eff_nodes) * (G_work.number_of_nodes() / n0)
                eff_rel.append(round(eff_now / eff_baseline, 5))

        return {
            "gcc_frac": gcc_fracs,
            "n_components": n_comps,
            "rel_efficiency": eff_rel,
        }

    strategies = {}
    for name, order in rankings.items():
        strategies[name] = _simulate_order(order)

    # Strategia Betweenness Adaptive (ricalcolo su k=150 pivot ogni 10 rimozioni fino a max_removed)
    G_ad = G_gcc_undir.copy()
    adaptive_order = []
    batch = 10
    while len(adaptive_order) < max_removed and G_ad.number_of_nodes() > 10:
        k_piv = min(150, G_ad.number_of_nodes())
        btw_now = nx.betweenness_centrality(G_ad, k=k_piv, seed=RANDOM_SEED + len(adaptive_order))
        top_batch = [u for u, _ in sorted(btw_now.items(), key=lambda x: x[1], reverse=True)[:batch]]
        for u in top_batch:
            if len(adaptive_order) < max_removed:
                adaptive_order.append(u)
                G_ad.remove_node(u)
    strategies["betweenness_adaptive"] = _simulate_order(adaptive_order)

    # Guasti casuali (20 repliche Monte Carlo con csgraph veloce)
    rand_gcc = []
    rand_comps = []
    rand_eff = []
    for t in range(min(20, n_random_trials)):
        perm = rng.permutation(all_nodes).tolist()
        res_t = _simulate_order(perm)
        rand_gcc.append(res_t["gcc_frac"])
        rand_comps.append(res_t["n_components"])
        rand_eff.append(res_t["rel_efficiency"])

    strategies["random_failure"] = {
        "gcc_frac_mean": [round(float(x), 5) for x in np.mean(rand_gcc, axis=0)],
        "gcc_frac_std": [round(float(x), 5) for x in np.std(rand_gcc, axis=0)],
        "n_components_mean": [round(float(x), 2) for x in np.mean(rand_comps, axis=0)],
        "rel_efficiency_mean": [round(float(x), 5) for x in np.mean(rand_eff, axis=0)],
        "rel_efficiency_std": [round(float(x), 5) for x in np.std(rand_eff, axis=0)],
    }

    # Riepilogo ai checkpoint chiave: 1%, 2%, 5%, 10%
    fracs = [round(100.0 * s / n0, 3) for s in eval_steps]

    def _at_pct(strat_key, target_pct):
        idx = int(np.argmin([abs(f - target_pct) for f in fracs]))
        d = strategies[strat_key]
        gcc_v = d["gcc_frac_mean"][idx] if "gcc_frac_mean" in d else d["gcc_frac"][idx]
        eff_v = d["rel_efficiency_mean"][idx] if "rel_efficiency_mean" in d else d["rel_efficiency"][idx]
        comp_v = d["n_components_mean"][idx] if "n_components_mean" in d else d["n_components"][idx]
        return {"actual_pct": fracs[idx], "removed_nodes": eval_steps[idx], "gcc_pct": round(100 * gcc_v, 2), "rel_efficiency_pct": round(100 * eff_v, 2), "n_components": comp_v}

    checkpoints = {
        sk: {f"{p}pct": _at_pct(sk, p) for p in [1.0, 2.0, 5.0, 10.0]}
        for sk in strategies
    }

    # Area sotto la curva di robustezza R (Schneider et al., 2011) integrata su [0, 10%]
    robustness_auc = {}
    x_norm = np.array(eval_steps, dtype=float) / max_removed
    for sk, d in strategies.items():
        y = np.array(d["gcc_frac_mean"] if "gcc_frac_mean" in d else d["gcc_frac"])
        robustness_auc[sk] = round(float(np.trapezoid(y, x_norm)), 4)

    return {
        "n0": int(n0),
        "max_removed": int(max_removed),
        "eval_steps": eval_steps,
        "eval_fracs_pct": fracs,
        "eff_baseline": round(float(eff_baseline), 5),
        "strategies": strategies,
        "checkpoints": checkpoints,
        "robustness_index_0_10pct": robustness_auc,
        "top32_betweenness_static": rankings["betweenness_static"][:32],
        "top32_betweenness_adaptive": adaptive_order[:32],
    }


def _simulate_sir_single(
    adj: Dict[int, List[tuple]],
    n_total: int,
    seed_nodes: List[int],
    blocked_nodes: set,
    beta_base: float,
    gamma: float,
    max_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulazione SIR a tempo discreto su grafo pesato.
    Stati: 0 = Suscettibile (S), 1 = Infetto (I), 2 = Rimossi/Guariti (R), 3 = Quarantenati (Q).
    La probabilità di contagio sull'arco (u, v) cresce dolcemente col peso operativo:
        p(u, v) = 1 - (1 - beta_base) ** (1 + log2(weight))
    """
    state = np.zeros(n_total, dtype=np.int8)
    for b in blocked_nodes:
        state[b] = 3
    for s in seed_nodes:
        if state[s] == 0:
            state[s] = 1

    S_hist = np.zeros(max_steps + 1, dtype=int)
    I_hist = np.zeros(max_steps + 1, dtype=int)
    R_hist = np.zeros(max_steps + 1, dtype=int)

    active_infected = [s for s in seed_nodes if state[s] == 1]
    n_quar = len(blocked_nodes)

    for t in range(max_steps + 1):
        n_I = len(active_infected)
        n_R = int(np.sum(state == 2))
        n_S = n_total - n_quar - n_I - n_R
        S_hist[t] = n_S
        I_hist[t] = n_I
        R_hist[t] = n_R

        if t == max_steps or n_I == 0:
            if t < max_steps:
                S_hist[t + 1:] = n_S
                I_hist[t + 1:] = 0
                R_hist[t + 1:] = n_R
            break

        new_infected = []
        still_infected = []

        for u in active_infected:
            # Tentativo di contagio verso vicini suscettibili
            for v, p_uv in adj[u]:
                if state[v] == 0 and rng.random() < p_uv:
                    state[v] = 1
                    new_infected.append(v)
            # Tentativo di guarigione / contenimento del nodo u
            if rng.random() < gamma:
                state[u] = 2
            else:
                still_infected.append(u)

        active_infected = still_infected + new_infected

    return S_hist, I_hist, R_hist


def run_sir_experiments(
    G_gcc_undir: nx.Graph,
    centrality_df,
    beta_base: float = 0.035,
    gamma: float = 0.20,
    max_steps: int = 80,
    n_trials: int = 50,
) -> Dict[str, Any]:
    """
    Due esperimenti SIR complementari sulla Giant Component (3.188 aeroporti):
    - Esperimento A: Superdiffusore (#1 GPG) vs Hub Europeo (#1 Degree) vs Aeroporto Periferico (grado 2)
    - Esperimento B: Contenimento preventivo chiudendo/immunizzando l'1% (32 aeroporti) per Betweenness, GPG, Degree vs Casuali vs Nessun intervento (innesco da un seed casuale ad alto traffico/top 100 o fisso non bloccato).
    """
    nodes = list(G_gcc_undir.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_total = len(nodes)

    # Precalcolo lista di adiacenza compatta con probabilità di trasmissione pesate
    adj = {i: [] for i in range(n_total)}
    for u, v, d in G_gcc_undir.edges(data=True):
        w = max(1.0, float(d.get("weight", 1)))
        p_uv = 1.0 - (1.0 - beta_base) ** (1.0 + np.log2(w))
        iu, iv = node_to_idx[u], node_to_idx[v]
        adj[iu].append((iv, p_uv))
        adj[iv].append((iu, p_uv))

    # Selezione seed significativi
    top_gpg_row = centrality_df.sort_values("gpg_50", ascending=False).iloc[0]
    top_deg_row = centrality_df.sort_values("degree_centrality", ascending=False).iloc[0]
    # Periferico: grado = 2, bassa closeness (es. aeroporto regionale remoto ma connesso alla GCC)
    periph_candidates = centrality_df[centrality_df["degree"] == 2].sort_values("closeness", ascending=True)
    periph_row = periph_candidates.iloc[len(periph_candidates) // 10]  # 10° percentile per evitare casi degeneri

    # Seed per Esperimento B (un hub di fascia medio-alta NON presente nei top 32 bloccati, es. 40°-60° per grado, come Roma FCO o simile)
    fco_rows = centrality_df[centrality_df["iata"] == "FCO"]
    if len(fco_rows) > 0:
        seed_b_row = fco_rows.iloc[0]
    else:
        seed_b_row = centrality_df.sort_values("degree", ascending=False).iloc[50]

    def _run_batch(seed_idx_list, blocked_idx_set, seed_offset):
        rng = np.random.default_rng(RANDOM_SEED + seed_offset)
        S_all, I_all, R_all = [], [], []
        peaks, peak_times, finals = [], [], []
        for _ in range(n_trials):
            S, I, R = _simulate_sir_single(
                adj, n_total, seed_idx_list, blocked_idx_set, beta_base, gamma, max_steps, rng
            )
            # Controllo conservazione S + I + R + Q == N
            assert np.all(S + I + R + len(blocked_idx_set) == n_total), "Violazione conservazione SIR!"
            S_all.append(S)
            I_all.append(I)
            R_all.append(R)
            peaks.append(int(I.max()))
            peak_times.append(int(np.argmax(I)))
            finals.append(int(R[-1]))

        S_arr, I_arr, R_arr = np.array(S_all), np.array(I_all), np.array(R_all)
        return {
            "S_mean": [round(float(x), 2) for x in S_arr.mean(axis=0)],
            "I_mean": [round(float(x), 2) for x in I_arr.mean(axis=0)],
            "I_std": [round(float(x), 2) for x in I_arr.std(axis=0)],
            "R_mean": [round(float(x), 2) for x in R_arr.mean(axis=0)],
            "R_std": [round(float(x), 2) for x in R_arr.std(axis=0)],
            "peak_I_mean": round(float(np.mean(peaks)), 1),
            "peak_I_pct": round(100.0 * float(np.mean(peaks)) / n_total, 2),
            "peak_time_mean": round(float(np.mean(peak_times)), 2),
            "final_R_mean": round(float(np.mean(finals)), 1),
            "final_R_pct": round(100.0 * float(np.mean(finals)) / n_total, 2),
            "extinction_rate_pct": round(100.0 * float(np.mean([f < 20 for f in finals])), 1),
        }

    # Esperimento A: Superdiffusore vs Periferia (usiamo 1 seed iniziale)
    exp_a = {
        "superspreader_gpg": {
            "seed_info": {"iata": top_gpg_row["iata"], "city": top_gpg_row["city"], "country": top_gpg_row["country"], "degree": int(top_gpg_row["degree"])},
            **_run_batch([node_to_idx[int(top_gpg_row["node"])]], set(), 100),
        },
        "hub_italy_fco": {
            "seed_info": {"iata": seed_b_row["iata"], "city": seed_b_row["city"], "country": seed_b_row["country"], "degree": int(seed_b_row["degree"])},
            **_run_batch([node_to_idx[int(seed_b_row["node"])]], set(), 200),
        },
        "peripheral_node": {
            "seed_info": {"iata": periph_row["iata"], "city": periph_row["city"], "country": periph_row["country"], "degree": int(periph_row["degree"])},
            **_run_batch([node_to_idx[int(periph_row["node"])]], set(), 300),
        },
    }

    # Esperimento B: Quarantena preventiva dei top 2% (64 aeroporti) vs 1% (32 aeroporti)
    # Usiamo 3% (~96 aeroporti) e 1% (32 aeroporti) — qui confrontiamo 2% (64 aeroporti) per avere un segnale chiarissimo!
    # Anzi: nel piano abbiamo citato top 1% (32) e possiamo confrontare top 1% (32) e top 3% (96) per ricchezza!
    k_quar = int(round(n_total * 0.02))  # 2% = 64 aeroporti; verifichiamo anche 1% = 32
    k_1pct = int(round(n_total * 0.01))  # 32 aeroporti

    # Scegliamo 5 seed iniziali di media importanza (non nei top 64 bloccati) per evitare estinzione stocastica immediata
    top64_union = set(centrality_df.sort_values("betweenness", ascending=False)["node"].head(k_quar))
    top64_union |= set(centrality_df.sort_values("degree_centrality", ascending=False)["node"].head(k_quar))
    top64_union |= set(centrality_df.sort_values("gpg_50", ascending=False)["node"].head(k_quar))
    mid_seeds_df = centrality_df[~centrality_df["node"].isin(top64_union)].sort_values("degree", ascending=False).head(5)
    seed_b_indices = [node_to_idx[int(n)] for n in mid_seeds_df["node"].tolist()]

    def _blocked_set(col, k):
        top_nodes = centrality_df.sort_values(col, ascending=False)["node"].head(k).tolist()
        return {node_to_idx[int(n)] for n in top_nodes}

    rng_rand_q = np.random.default_rng(RANDOM_SEED + 999)
    avail = [i for i in range(n_total) if i not in seed_b_indices]
    rand_block_1pct = set(rng_rand_q.choice(avail, size=k_1pct, replace=False).tolist())
    rand_block_2pct = set(rng_rand_q.choice(avail, size=k_quar, replace=False).tolist())

    exp_b_1pct = {
        "no_intervention": _run_batch(seed_b_indices, set(), 400),
        "random_1pct": _run_batch(seed_b_indices, rand_block_1pct, 410),
        "degree_1pct": _run_batch(seed_b_indices, _blocked_set("degree_centrality", k_1pct), 420),
        "gpg_1pct": _run_batch(seed_b_indices, _blocked_set("gpg_50", k_1pct), 430),
        "betweenness_1pct": _run_batch(seed_b_indices, _blocked_set("betweenness", k_1pct), 440),
    }

    exp_b_2pct = {
        "no_intervention": exp_b_1pct["no_intervention"],
        "random_2pct": _run_batch(seed_b_indices, rand_block_2pct, 510),
        "degree_2pct": _run_batch(seed_b_indices, _blocked_set("degree_centrality", k_quar), 520),
        "gpg_2pct": _run_batch(seed_b_indices, _blocked_set("gpg_50", k_quar), 530),
        "betweenness_2pct": _run_batch(seed_b_indices, _blocked_set("betweenness", k_quar), 540),
    }

    # Calcolo R0 di rete teorico approssimato: R0_net = (beta_eff / gamma) * (<k^2> - <k>) / <k>
    degs = np.array([d for _, d in G_gcc_undir.degree()], dtype=float)
    excess_deg = float((np.mean(degs ** 2) - np.mean(degs)) / np.mean(degs))
    mean_p = float(np.mean([p for lst in adj.values() for _, p in lst]))
    r0_network_approx = (mean_p / gamma) * excess_deg

    return {
        "parameters": {
            "beta_base": beta_base,
            "mean_edge_transmission_prob": round(mean_p, 4),
            "gamma": gamma,
            "max_steps": max_steps,
            "n_trials": n_trials,
            "n_nodes": int(n_total),
            "excess_degree": round(excess_deg, 2),
            "r0_network_approx": round(float(r0_network_approx), 2),
            "k_1pct": int(k_1pct),
            "k_2pct": int(k_quar),
            "exp_b_seeds": mid_seeds_df[["iata", "city", "country", "degree"]].to_dict("records"),
        },
        "experiment_a": exp_a,
        "experiment_b_1pct": exp_b_1pct,
        "experiment_b_2pct": exp_b_2pct,
    }
