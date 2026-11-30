"""
Metriche globali, analisi Power-Law / Pareto / Paradosso dell'amicizia,
misure di centralità (Degree, Closeness, Betweenness, Eigenvector, PageRank)
e Geometric Potential Gain (GPG) secondo la formulazione del corso A.A. 2026/2027.
"""

from collections import Counter
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr, kendalltau


def fast_all_pairs_distances(G: nx.Graph, weight: str | None = None) -> tuple[list, np.ndarray]:
    """Calcola la matrice esatta di tutte le distanze minime via SciPy C-compiled csgraph."""
    nodes = list(G.nodes())
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight=weight, format="csr")
    dist_mat = shortest_path(A, directed=G.is_directed(), unweighted=(weight is None))
    return nodes, dist_mat


def compute_basic_metrics(G_dir: nx.DiGraph, G_undir: nx.Graph, compute_connectivity: bool = False) -> Dict[str, Any]:
    """Calcola le metriche globali standard (Networkx.pdf + slide del corso)."""
    n = G_dir.number_of_nodes()
    m_dir = G_dir.number_of_edges()
    m_undir = G_undir.number_of_edges()

    # Densità semplice e pesata (sul grafo non diretto e diretto)
    dens_dir = nx.density(G_dir)
    dens_undir = nx.density(G_undir)
    total_w_dir = sum(d.get("weight", 1) for _, _, d in G_dir.edges(data=True))
    max_edges_dir = n * (n - 1) if n > 1 else 1
    weighted_dens_dir = total_w_dir / max_edges_dir

    total_w_undir = sum(d.get("weight", 1) for _, _, d in G_undir.edges(data=True))
    max_edges_undir = n * (n - 1) / 2 if n > 1 else 1
    weighted_dens_undir = total_w_undir / max_edges_undir

    wcc_sizes = sorted([len(c) for c in nx.weakly_connected_components(G_dir)], reverse=True)
    scc_sizes = sorted([len(c) for c in nx.strongly_connected_components(G_dir)], reverse=True)

    # Giant connected component non diretta per distanze, raggio, diametro, centro, periferia
    largest_cc = max(nx.connected_components(G_undir), key=len)
    G_gcc = G_undir.subgraph(largest_cc)

    # All-pairs BFS una sola volta sulla Giant Component per efficienza
    ecc = {}
    dist_sum = 0
    pair_count = 0
    for src, lengths in nx.all_pairs_shortest_path_length(G_gcc):
        vals = list(lengths.values())
        ecc[src] = max(vals)
        dist_sum += sum(vals)
        pair_count += len(vals) - 1

    avg_path_len = dist_sum / pair_count if pair_count > 0 else 0.0
    diameter = max(ecc.values())
    radius = min(ecc.values())
    center_nodes = [k for k, v in ecc.items() if v == radius]
    periphery_nodes = [k for k, v in ecc.items() if v == diameter]

    degs = [d for _, d in G_undir.degree()]
    w_degs = [d for _, d in G_undir.degree(weight="weight")]
    avg_clust = nx.average_clustering(G_undir)
    transitivity = nx.transitivity(G_undir)
    reciprocity = nx.reciprocity(G_dir) if m_dir > 0 else 0.0
    assortativity = nx.degree_assortativity_coefficient(G_undir) if m_undir > 1 else 0.0

    res = {
        "n_nodes": int(n),
        "n_edges_directed": int(m_dir),
        "n_edges_undirected": int(m_undir),
        "density_directed": float(dens_dir),
        "density_undirected": float(dens_undir),
        "weighted_density_directed": float(weighted_dens_dir),
        "weighted_density_undirected": float(weighted_dens_undir),
        "reciprocity": float(reciprocity),
        "n_wcc": int(len(wcc_sizes)),
        "wcc_sizes": wcc_sizes[:10],
        "gcc_size": int(wcc_sizes[0]),
        "gcc_pct": round(100.0 * wcc_sizes[0] / n, 2),
        "n_scc": int(len(scc_sizes)),
        "scc_max_size": int(scc_sizes[0]),
        "scc_pct": round(100.0 * scc_sizes[0] / n, 2),
        "is_connected_undir": bool(nx.is_connected(G_undir)),
        "degree_mean": float(np.mean(degs)),
        "degree_median": float(np.median(degs)),
        "degree_std": float(np.std(degs)),
        "degree_max": int(np.max(degs)),
        "degree_min": int(np.min(degs)),
        "weighted_degree_mean": float(np.mean(w_degs)),
        "avg_clustering": float(avg_clust),
        "transitivity": float(transitivity),
        "degree_assortativity": float(assortativity),
        "avg_shortest_path_gcc": float(avg_path_len),
        "diameter_gcc": int(diameter),
        "radius_gcc": int(radius),
        "eccentricity_mean_gcc": float(np.mean(list(ecc.values()))),
        "center_count": int(len(center_nodes)),
        "center_iata": [G_undir.nodes[x]["iata"] for x in center_nodes[:15]],
        "periphery_count": int(len(periphery_nodes)),
        "periphery_iata": [G_undir.nodes[x]["iata"] for x in periphery_nodes[:15]],
        "eccentricity_dist": dict(sorted(Counter(ecc.values()).items())),
    }

    if compute_connectivity:
        res["node_connectivity_gcc"] = int(nx.node_connectivity(G_gcc))
        res["edge_connectivity_gcc"] = int(nx.edge_connectivity(G_gcc))

    return res


def analyze_powerlaw_and_pareto(G_undir: nx.Graph, xmin: int = 10) -> Dict[str, Any]:
    """
    Verifica empirica Power-Law (CCDF log-log, stima MLE di Clauset-Shalizi-Newman per gamma/alpha),
    curva di Pareto (concentrazione 80/20) e Paradosso dell'amicizia.
    """
    degs = np.array([d for _, d in G_undir.degree() if d > 0], dtype=float)
    degs_sorted = np.sort(degs)[::-1]

    # CCDF empirica: P(K >= k)
    unique_k = np.sort(np.unique(degs))
    ccdf = np.array([(degs >= k).mean() for k in unique_k])

    # Stima MLE discreta sulla coda k >= xmin: gamma = 1 + n / sum(ln(k / (xmin - 0.5)))
    tail = degs[degs >= xmin]
    gamma_mle = 1.0 + len(tail) / np.sum(np.log(tail / (xmin - 0.5)))
    # Fit lineare log-log sulla CCDF per k >= xmin: log(P(K>=k)) = c - alpha * log(k), dove gamma = alpha + 1
    mask = (unique_k >= xmin) & (ccdf > 0)
    slope, intercept = np.polyfit(np.log10(unique_k[mask]), np.log10(ccdf[mask]), 1)
    y_pred = slope * np.log10(unique_k[mask]) + intercept
    ss_res = np.sum((np.log10(ccdf[mask]) - y_pred) ** 2)
    ss_tot = np.sum((np.log10(ccdf[mask]) - np.mean(np.log10(ccdf[mask]))) ** 2)
    r2_ccdf = 1.0 - ss_res / ss_tot

    # Verifica Pareto (quota di collegamenti detenuta dal top 1%, 5%, 10%, 20% degli aeroporti)
    cum_share = np.cumsum(degs_sorted) / np.sum(degs_sorted)
    n_tot = len(degs_sorted)
    pareto_shares = {}
    for pct in [1, 5, 10, 20]:
        idx = max(1, int(round(n_tot * pct / 100.0))) - 1
        pareto_shares[f"top_{pct}pct"] = round(100.0 * float(cum_share[idx]), 2)

    # Quota nodi necessaria per l'80% delle connessioni
    idx_80 = int(np.searchsorted(cum_share, 0.80))
    pct_nodes_for_80 = round(100.0 * (idx_80 + 1) / n_tot, 2)

    # Paradosso dell'amicizia: E[k] vs E[k_vicini] = E[k^2] / E[k]
    mean_k = float(np.mean(degs))
    mean_k_neighbors_exact = float(np.mean(degs ** 2) / mean_k)
    # Anche media del grado medio dei vicini per nodo (media sui nodi)
    per_node_nb_mean = []
    nodes_with_higher_nb = 0
    for u in G_undir.nodes():
        nbs = list(G_undir.neighbors(u))
        if not nbs:
            continue
        avg_nb = float(np.mean([G_undir.degree(v) for v in nbs]))
        per_node_nb_mean.append(avg_nb)
        if avg_nb > G_undir.degree(u):
            nodes_with_higher_nb += 1

    return {
        "xmin": int(xmin),
        "n_tail": int(len(tail)),
        "gamma_mle": round(float(gamma_mle), 4),
        "alpha_ccdf_slope": round(float(-slope), 4),
        "gamma_from_ccdf": round(float(1.0 - slope), 4),
        "r2_ccdf_loglog": round(float(r2_ccdf), 4),
        "pareto_shares_pct": pareto_shares,
        "pct_nodes_for_80pct_edges": pct_nodes_for_80,
        "friendship_paradox": {
            "mean_degree": round(mean_k, 3),
            "expected_neighbor_degree_edge_weighted": round(mean_k_neighbors_exact, 3),
            "mean_of_node_avg_neighbor_degree": round(float(np.mean(per_node_nb_mean)), 3),
            "pct_nodes_experiencing_paradox": round(100.0 * nodes_with_higher_nb / len(per_node_nb_mean), 2),
        },
        "unique_k": unique_k.tolist(),
        "ccdf": ccdf.tolist(),
        "pareto_x_pct": (100.0 * np.arange(1, n_tot + 1) / n_tot).tolist(),
        "pareto_y_pct": (100.0 * cum_share).tolist(),
        "ccdf_fit_intercept": float(intercept),
        "ccdf_fit_slope": float(slope),
    }


def compute_gpg(G: nx.Graph, deltas: List[float], dist_mat: np.ndarray | None = None, nodes: list | None = None) -> Dict[float, Dict[int, float]]:
    """
    Calcola il Geometric Potential Gain (GPG) dalla slide 69 del corso 2026/2027:
        GPG(i) = sum_{k=1}^{D} g_i(k) * delta^(k-1)
    dove g_i(k) è il numero di nodi a distanza geodesica k dal nodo i.
    """
    if dist_mat is None or nodes is None:
        nodes, dist_mat = fast_all_pairs_distances(G, weight=None)

    n = len(nodes)
    valid = (dist_mat >= 1) & np.isfinite(dist_mat)
    results = {}
    for delta in deltas:
        # delta^(k - 1) su tutte le coppie finite con k >= 1
        contrib = np.where(valid, np.power(delta, np.where(valid, dist_mat - 1.0, 0.0)), 0.0)
        vals = contrib.sum(axis=1)
        results[delta] = {nodes[i]: float(vals[i]) for i in range(n)}
    return results


def compute_all_centralities(
    G_gcc_dir: nx.DiGraph,
    G_gcc_undir: nx.Graph,
    deltas: List[float],
    compute_geo_closeness: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Calcola tutte le centralità richieste da Networkx.pdf + slide 2026/2027:
    - Degree (in, out, undirected, weighted strength)
    - Closeness (hop-based e opzionalmente distance-based in km, via SciPy csgraph esatto)
    - Betweenness (esatta via Brandes su G_gcc_undir)
    - Eigenvector (su G_gcc_undir, convergenza garantita su GCC)
    - PageRank (alpha=0.85 su G_gcc_dir, sia non pesato sia pesato)
    - Geometric Potential Gain (GPG) per ogni delta in deltas
    """
    nodes = list(G_gcc_undir.nodes())
    n_cnt = len(nodes)

    deg_cent = nx.degree_centrality(G_gcc_undir)
    in_deg_cent = nx.in_degree_centrality(G_gcc_dir)
    out_deg_cent = nx.out_degree_centrality(G_gcc_dir)
    raw_deg = dict(G_gcc_undir.degree())
    strength = dict(G_gcc_undir.degree(weight="weight"))

    # Distanze esatte non pesate (usate per Closeness esatta e GPG esatto in <0.5s!)
    _, dist_unw = fast_all_pairs_distances(G_gcc_undir, weight=None)
    dist_sums = dist_unw.sum(axis=1)
    closeness = {nodes[i]: float((n_cnt - 1) / dist_sums[i]) if dist_sums[i] > 0 else 0.0 for i in range(n_cnt)}
    gpg_dict = compute_gpg(G_gcc_undir, deltas, dist_mat=dist_unw, nodes=nodes)

    geo_closeness = None
    if compute_geo_closeness:
        # Closeness esatta pesata per distanza geografica (km) via Dijkstra C-compiled
        _, dist_km = fast_all_pairs_distances(G_gcc_undir, weight="distance")
        km_sums = dist_km.sum(axis=1)
        geo_closeness = {nodes[i]: float((n_cnt - 1) / km_sums[i]) if km_sums[i] > 0 else 0.0 for i in range(n_cnt)}

    betweenness = nx.betweenness_centrality(G_gcc_undir, normalized=True)
    eigenvector = nx.eigenvector_centrality(G_gcc_undir, max_iter=1000, tol=1e-6)
    pagerank_unw = nx.pagerank(G_gcc_dir, alpha=0.85, weight=None)
    pagerank_w = nx.pagerank(G_gcc_dir, alpha=0.85, weight="weight")

    rows = []
    for n in nodes:
        nd = G_gcc_undir.nodes[n]
        row = {
            "node": n,
            "iata": nd["iata"],
            "name": nd["name"],
            "city": nd["city"],
            "country": nd["country"],
            "macro_region": nd["macro_region"],
            "lat": nd["lat"],
            "lon": nd["lon"],
            "degree": raw_deg[n],
            "strength": strength[n],
            "degree_centrality": deg_cent[n],
            "in_degree_centrality": in_deg_cent[n],
            "out_degree_centrality": out_deg_cent[n],
            "closeness": closeness[n],
            "betweenness": betweenness[n],
            "eigenvector": eigenvector[n],
            "pagerank": pagerank_unw[n],
            "pagerank_weighted": pagerank_w[n],
        }
        if geo_closeness is not None:
            row["closeness_km"] = geo_closeness[n]
        for delta in deltas:
            key = f"gpg_{int(round(delta * 100)):02d}"
            row[key] = gpg_dict[delta][n]
        rows.append(row)

    df = pd.DataFrame(rows)

    # Correlazioni di Spearman e Kendall tra le 6 metriche principali
    metric_cols = [
        "degree_centrality", "closeness", "betweenness",
        "eigenvector", "pagerank_weighted", "gpg_50",
    ]
    spearman_mat = {}
    kendall_mat = {}
    for c1 in metric_cols:
        spearman_mat[c1] = {}
        kendall_mat[c1] = {}
        for c2 in metric_cols:
            r_s, _ = spearmanr(df[c1], df[c2])
            r_k, _ = kendalltau(df[c1], df[c2])
            spearman_mat[c1][c2] = round(float(r_s), 4)
            kendall_mat[c1][c2] = round(float(r_k), 4)

    # Correlazioni specifiche del GPG al variare di delta con Degree e Closeness
    gpg_corr = {}
    for delta in deltas:
        col = f"gpg_{int(round(delta * 100)):02d}"
        gpg_corr[col] = {
            "spearman_degree": round(float(spearmanr(df[col], df["degree_centrality"])[0]), 4),
            "spearman_closeness": round(float(spearmanr(df[col], df["closeness"])[0]), 4),
            "spearman_eigenvector": round(float(spearmanr(df[col], df["eigenvector"])[0]), 4),
            "spearman_betweenness": round(float(spearmanr(df[col], df["betweenness"])[0]), 4),
        }

    # Identificazione "bridge anomali": nodi con alto rapporto Betweenness / Degree (con degree >= 5)
    df["bridge_ratio"] = np.where(df["degree"] >= 5, df["betweenness"] / (df["degree_centrality"] + 1e-9), 0.0)
    anomalies = (
        df[df["degree"].between(5, 100)]
        .sort_values("betweenness", ascending=False)
        .head(15)[["node", "iata", "name", "city", "country", "degree", "betweenness", "closeness", "gpg_50", "bridge_ratio"]]
        .to_dict("records")
    )

    # Costruzione classifiche Top 15 e Bottom 5 per ogni metrica
    def _top_records(col, k=15, ascending=False):
        sub = df.sort_values(col, ascending=ascending).head(k)
        return sub[["node", "iata", "name", "city", "country", "degree", col]].to_dict("records")

    summary = {
        "n_nodes": int(len(df)),
        "top15": {
            "degree": _top_records("degree_centrality", 15),
            "strength": _top_records("strength", 15),
            "closeness": _top_records("closeness", 15),
            "betweenness": _top_records("betweenness", 15),
            "eigenvector": _top_records("eigenvector", 15),
            "pagerank": _top_records("pagerank", 15),
            "pagerank_weighted": _top_records("pagerank_weighted", 15),
            "gpg_25": _top_records("gpg_25", 15),
            "gpg_50": _top_records("gpg_50", 15),
            "gpg_75": _top_records("gpg_75", 15),
        },
        "bottom5": {
            "degree": _top_records("degree_centrality", 5, ascending=True),
            "closeness": _top_records("closeness", 5, ascending=True),
            "betweenness": _top_records("betweenness", 5, ascending=True),
            "eigenvector": _top_records("eigenvector", 5, ascending=True),
            "gpg_50": _top_records("gpg_50", 5, ascending=True),
        },
        "summary_stats": {
            col: {
                "mean": round(float(df[col].mean()), 6),
                "median": round(float(df[col].median()), 6),
                "std": round(float(df[col].std()), 6),
                "max": round(float(df[col].max()), 6),
                "min": round(float(df[col].min()), 6),
                "zero_pct": round(100.0 * float((df[col] == 0).mean()), 2),
            }
            for col in metric_cols + ["gpg_25", "gpg_75"]
        },
        "spearman_matrix": spearman_mat,
        "kendall_matrix": kendall_mat,
        "gpg_delta_correlations": gpg_corr,
        "bridge_anomalies": anomalies,
    }
    if compute_geo_closeness:
        summary["top15"]["closeness_km"] = _top_records("closeness_km", 15)

    return df, summary
