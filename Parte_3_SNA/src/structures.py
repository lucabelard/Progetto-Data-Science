"""
Analisi strutturale a micro e mesoscala (Capitolo 4):
- Triad Census (16 configurazioni dirette) e benchmark Small-World (vs Erdos-Renyi)
- Decomposizione K-Core e isolamento Main Core
- Analisi delle Clique massimali (Globale, Europa, Italia)
- Ego-Network comparate su 3 archetipi strutturali (Top Bridge, Roma FCO, Ancona AOI)
- Community Detection (Louvain, Greedy Modularity, Girvan-Newman) con validazione esterna (NMI, ARI, purezza)
"""

from collections import Counter
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse.csgraph import shortest_path
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

from .config import RANDOM_SEED


def _fast_avg_shortest_path(G: nx.Graph) -> float:
    A = nx.to_scipy_sparse_array(G, format="csr")
    d = shortest_path(A, directed=G.is_directed(), unweighted=True)
    n = d.shape[0]
    return float(d.sum() / (n * (n - 1)))


def analyze_triads_and_small_world(G_dir: nx.DiGraph, G_gcc_undir: nx.Graph) -> Dict[str, Any]:
    """Calcola il Triad Census sulle 16 configurazioni dirette e il coefficiente Small-World sigma."""
    census = nx.triadic_census(G_dir)
    n_dir = G_dir.number_of_nodes()
    total_triads = n_dir * (n_dir - 1) * (n_dir - 2) // 6
    assert sum(census.values()) == total_triads, "Somma del Triad Census non coerente con C(N,3)"

    # Triadi non banali (almeno 2 archi / connesse)
    connected_keys = [k for k in census if k not in ("003", "012", "102")]
    connected_total = sum(census[k] for k in connected_keys)
    # Triadi aperte (buchi strutturali simmetrici 201 + asimmetrici 021D/U/C, 111D/U) vs chiuse (300, 210, 120*, 030*)
    closed_keys = ["030T", "030C", "120D", "120U", "120C", "210", "300"]
    open_keys = ["021D", "021U", "021C", "111D", "111U", "201"]
    n_closed = sum(census[k] for k in closed_keys)
    n_open = sum(census[k] for k in open_keys)

    # Profilo C(k): clustering medio al variare del grado k (firma di rete gerarchica)
    clust_map = nx.clustering(G_gcc_undir)
    deg_clust = {}
    for u, c in clust_map.items():
        k = G_gcc_undir.degree(u)
        if k >= 2:
            deg_clust.setdefault(k, []).append(c)
    ck_profile = {int(k): round(float(np.mean(vs)), 4) for k, vs in sorted(deg_clust.items())}

    # Benchmark Small-World rispetto a grafo casuale Erdos-Renyi G(n, m) equivalente
    n_gcc = G_gcc_undir.number_of_nodes()
    m_gcc = G_gcc_undir.number_of_edges()
    c_real = nx.average_clustering(G_gcc_undir)
    l_real = _fast_avg_shortest_path(G_gcc_undir)

    # Media su 5 grafi casuali Erdos-Renyi equivalenti (riproducibili)
    c_rands, l_rands = [], []
    for s in range(5):
        G_er = nx.gnm_random_graph(n_gcc, m_gcc, seed=RANDOM_SEED + s)
        er_gcc = G_er.subgraph(max(nx.connected_components(G_er), key=len))
        c_rands.append(nx.average_clustering(er_gcc))
        l_rands.append(_fast_avg_shortest_path(er_gcc))

    c_rand = float(np.mean(c_rands))
    l_rand = float(np.mean(l_rands))
    gamma_sw = c_real / c_rand
    lambda_sw = l_real / l_rand
    sigma_sw = gamma_sw / lambda_sw

    return {
        "triad_census": {k: int(v) for k, v in census.items()},
        "total_triads": int(total_triads),
        "connected_triads": int(connected_total),
        "open_triads": int(n_open),
        "closed_triads": int(n_closed),
        "triad_closure_ratio_pct": round(100.0 * n_closed / connected_total, 2),
        "mutual_closed_300": int(census["300"]),
        "mutual_open_201_structural_holes": int(census["201"]),
        "ck_profile": ck_profile,
        "small_world": {
            "C_real": round(float(c_real), 4),
            "C_rand_ER": round(c_rand, 5),
            "L_real": round(float(l_real), 4),
            "L_rand_ER": round(l_rand, 4),
            "C_ratio_gamma": round(float(gamma_sw), 2),
            "L_ratio_lambda": round(float(lambda_sw), 3),
            "sigma_humphries_gurney": round(float(sigma_sw), 2),
        },
    }


def analyze_kcore_and_cliques(
    G_gcc_undir: nx.Graph,
    G_it_gcc: nx.Graph,
    G_eu_gcc: nx.Graph,
) -> Dict[str, Any]:
    """Analisi K-Core (Main Core) su Globale e Italia + Clique massimali."""
    # K-Core Globale
    core_nums = nx.core_number(G_gcc_undir)
    k_max = max(core_nums.values())
    main_core_nodes = [n for n, k in core_nums.items() if k == k_max]
    G_main_core = G_gcc_undir.subgraph(main_core_nodes).copy()

    # K-Core Italia
    it_cores = nx.core_number(G_it_gcc)
    it_k_max = max(it_cores.values())
    it_main_nodes = [n for n, k in it_cores.items() if k == it_k_max]
    G_it_main = G_it_gcc.subgraph(it_main_nodes).copy()

    # Clique massimali (su Italia, Europa e Globale)
    def _clique_summary(G: nx.Graph, name: str):
        cliques = list(nx.find_cliques(G))
        sizes = Counter(len(c) for c in cliques)
        max_size = max(sizes.keys())
        max_cliques = [c for c in cliques if len(c) == max_size]
        # Conta occorrenze dei nodi nelle clique >= 4
        ge4 = [c for c in cliques if len(c) >= 4]
        occ = Counter(n for c in ge4 for n in c)
        top_clique_hubs = [
            {"node": n, "iata": G.nodes[n]["iata"], "city": G.nodes[n]["city"], "country": G.nodes[n]["country"], "n_cliques_ge4": cnt}
            for n, cnt in occ.most_common(10)
        ]
        return {
            "graph": name,
            "total_maximal_cliques": int(len(cliques)),
            "cliques_ge_4": int(len(ge4)),
            "max_clique_size": int(max_size),
            "n_max_cliques": int(len(max_cliques)),
            "size_distribution": {int(k): int(v) for k, v in sorted(sizes.items())},
            "example_max_clique_nodes": [int(n) for n in max_cliques[0]],
            "example_max_clique_iata": [G.nodes[n]["iata"] for n in max_cliques[0]],
            "example_max_clique_details": [
                {"iata": G.nodes[n]["iata"], "city": G.nodes[n]["city"], "country": G.nodes[n]["country"]}
                for n in max_cliques[0]
            ],
            "top_clique_hubs": top_clique_hubs,
        }

    clq_global = _clique_summary(G_gcc_undir, "Globale")
    clq_eu = _clique_summary(G_eu_gcc, "Europa")
    clq_it = _clique_summary(G_it_gcc, "Italia")

    # Composizione per macro-regione del Main Core globale
    mc_regions = Counter(G_gcc_undir.nodes[n]["macro_region"] for n in main_core_nodes)
    mc_countries = Counter(G_gcc_undir.nodes[n]["country"] for n in main_core_nodes)

    return {
        "global_kcore": {
            "k_max": int(k_max),
            "main_core_nodes_count": int(G_main_core.number_of_nodes()),
            "main_core_edges_count": int(G_main_core.number_of_edges()),
            "main_core_density": round(float(nx.density(G_main_core)), 4),
            "shell_distribution": {int(k): int(v) for k, v in sorted(Counter(core_nums.values()).items())},
            "main_core_regions": dict(mc_regions.most_common()),
            "main_core_top_countries": dict(mc_countries.most_common(10)),
            "main_core_node_ids": [int(n) for n in main_core_nodes],
            "main_core_iata": sorted([G_gcc_undir.nodes[n]["iata"] for n in main_core_nodes]),
        },
        "italy_kcore": {
            "k_max": int(it_k_max),
            "main_core_nodes_count": int(G_it_main.number_of_nodes()),
            "main_core_edges_count": int(G_it_main.number_of_edges()),
            "main_core_density": round(float(nx.density(G_it_main)), 4),
            "shell_distribution": {int(k): int(v) for k, v in sorted(Counter(it_cores.values()).items())},
            "main_core_iata": sorted([G_it_gcc.nodes[n]["iata"] for n in it_main_nodes]),
        },
        "cliques": {
            "global": clq_global,
            "europe": clq_eu,
            "italy": clq_it,
        },
    }


def analyze_ego_networks(G_gcc_undir: nx.Graph, ego_nodes: Dict[str, int]) -> Tuple[Dict[str, nx.Graph], Dict[str, Any]]:
    """
    Costruisce e confronta le Ego-Network (raggio 1) per i 3 archetipi scelti:
    - Top Bridge globale
    - Hub italiano (Roma FCO)
    - Aeroporto regionale (Ancona AOI)
    Misura anche i buchi strutturali (componenti connesse degli alter rimuovendo l'ego,
    effective size di Burt e constraint locale).
    """
    ego_graphs = {}
    ego_stats = {}

    for label, node_id in ego_nodes.items():
        G_ego = nx.ego_graph(G_gcc_undir, node_id, radius=1)
        ego_graphs[label] = G_ego
        nd = G_gcc_undir.nodes[node_id]

        # Sottografo degli alter (rimuovendo l'ego) per quantificare i buchi strutturali
        alters = [u for u in G_ego.nodes() if u != node_id]
        G_alters = G_ego.subgraph(alters)
        alter_components = nx.number_connected_components(G_alters) if len(alters) > 0 else 0
        alter_edges = G_alters.number_of_edges()
        alter_density = nx.density(G_alters) if len(alters) > 1 else 0.0
        # Effective size di Burt (versione non pesata): n - 2*t/n, dove t = archi tra alter
        eff_size = len(alters) - (2.0 * alter_edges / len(alters)) if len(alters) > 0 else 0.0

        regions_reached = Counter(G_gcc_undir.nodes[u]["macro_region"] for u in alters)
        countries_reached = len({G_gcc_undir.nodes[u]["country"] for u in alters})

        ego_stats[label] = {
            "node": int(node_id),
            "iata": nd["iata"],
            "name": nd["name"],
            "city": nd["city"],
            "country": nd["country"],
            "n_alters": int(len(alters)),
            "ego_nodes": int(G_ego.number_of_nodes()),
            "ego_edges": int(G_ego.number_of_edges()),
            "ego_density": round(float(nx.density(G_ego)), 4),
            "alter_edges": int(alter_edges),
            "alter_density_clustering": round(float(alter_density), 4),
            "alter_connected_components": int(alter_components),
            "burt_effective_size": round(float(eff_size), 2),
            "burt_efficiency": round(float(eff_size / len(alters)), 4) if len(alters) > 0 else 0.0,
            "countries_reached": int(countries_reached),
            "regions_reached": dict(regions_reached.most_common()),
            "alters_iata": [G_gcc_undir.nodes[u]["iata"] for u in sorted(alters, key=lambda x: G_gcc_undir.degree(x), reverse=True)[:15]],
        }

    return ego_graphs, ego_stats


def _partition_to_labels(G: nx.Graph, communities: List[set]) -> Tuple[Dict[int, int], List[int]]:
    node_to_comm = {}
    # Ordina le community per dimensione decrescente così Comm 0 è la più grande
    comms_sorted = sorted(communities, key=len, reverse=True)
    for cid, comm in enumerate(comms_sorted):
        for n in comm:
            node_to_comm[n] = cid
    nodes = list(G.nodes())
    return node_to_comm, [node_to_comm[n] for n in nodes]


def analyze_communities(G_gcc_undir: nx.Graph, G_it_gcc: nx.Graph) -> Dict[str, Any]:
    """
    Community Detection:
    - Globale (Giant WCC): Louvain (pesato e non pesato) vs Greedy Modularity (bonus Networkx.pdf)
      + validazione esterna rispetto alle 7 macro-regioni geografiche (NMI, ARI, purezza, confusion matrix).
    - Italia (34 nodi): confronto a 3 vie Girvan-Newman esatto vs Louvain vs Greedy Modularity.
    """
    # 1. GLOBALE
    louvain_w = list(nx.community.louvain_communities(G_gcc_undir, weight="weight", seed=RANDOM_SEED))
    louvain_unw = list(nx.community.louvain_communities(G_gcc_undir, weight=None, seed=RANDOM_SEED))
    greedy_w = list(nx.community.greedy_modularity_communities(G_gcc_undir, weight="weight"))
    greedy_unw = list(nx.community.greedy_modularity_communities(G_gcc_undir, weight=None))

    nodes_g = list(G_gcc_undir.nodes())
    true_regions = [G_gcc_undir.nodes[n]["macro_region"] for n in nodes_g]

    def _eval_global(comms, name):
        n2c, pred = _partition_to_labels(G_gcc_undir, comms)
        q_w = nx.community.modularity(G_gcc_undir, comms, weight="weight")
        q_u = nx.community.modularity(G_gcc_undir, comms, weight=None)
        nmi = normalized_mutual_info_score(true_regions, pred)
        ari = adjusted_rand_score(true_regions, pred)
        # Purezza geografica: frazione di nodi nella macro-regione maggioritaria di ciascuna community
        correct = 0
        comm_profiles = []
        comms_sorted = sorted(comms, key=len, reverse=True)
        for cid, c in enumerate(comms_sorted):
            reg_cnt = Counter(G_gcc_undir.nodes[n]["macro_region"] for n in c)
            dom_reg, dom_n = reg_cnt.most_common(1)[0]
            correct += dom_n
            top_hubs = sorted(c, key=lambda x: G_gcc_undir.degree(x), reverse=True)[:4]
            comm_profiles.append({
                "community_id": cid,
                "size": int(len(c)),
                "dominant_region": dom_reg,
                "purity_pct": round(100.0 * dom_n / len(c), 2),
                "region_breakdown": dict(reg_cnt.most_common(4)),
                "top_hubs": [f"{G_gcc_undir.nodes[x]['iata']} ({G_gcc_undir.nodes[x]['city']})" for x in top_hubs],
            })
        purity = correct / len(nodes_g)
        return {
            "method": name,
            "n_communities": int(len(comms)),
            "modularity_weighted": round(float(q_w), 4),
            "modularity_unweighted": round(float(q_u), 4),
            "nmi_vs_macro_region": round(float(nmi), 4),
            "ari_vs_macro_region": round(float(ari), 4),
            "purity_vs_macro_region_pct": round(100.0 * float(purity), 2),
            "sizes": [int(len(c)) for c in comms_sorted],
            "profiles": comm_profiles,
            "node_to_comm": n2c,
        }

    res_louvain_w = _eval_global(louvain_w, "Louvain (pesato)")
    res_louvain_u = _eval_global(louvain_unw, "Louvain (non pesato)")
    res_greedy_w = _eval_global(greedy_w, "Greedy Modularity (pesato)")
    res_greedy_u = _eval_global(greedy_unw, "Greedy Modularity (non pesato)")

    # 2. ITALIA (34 nodi): Girvan-Newman esatto vs Louvain vs Greedy Modularity
    it_louvain = sorted(nx.community.louvain_communities(G_it_gcc, weight="weight", seed=RANDOM_SEED), key=len, reverse=True)
    it_greedy = sorted(nx.community.greedy_modularity_communities(G_it_gcc, weight="weight"), key=len, reverse=True)

    # Esplora le prime 12 divisioni di Girvan-Newman e seleziona quella a modularità massima
    gn_gen = nx.community.girvan_newman(G_it_gcc)
    gn_curve = []
    best_gn_comms = None
    best_gn_q = -1.0
    for step in range(1, 13):
        try:
            comms = [set(c) for c in next(gn_gen)]
        except StopIteration:
            break
        q_u = nx.community.modularity(G_it_gcc, comms, weight=None)
        q_w = nx.community.modularity(G_it_gcc, comms, weight="weight")
        gn_curve.append({"n_communities": len(comms), "modularity_unweighted": round(float(q_u), 4), "modularity_weighted": round(float(q_w), 4)})
        if q_u > best_gn_q:
            best_gn_q = q_u
            best_gn_comms = sorted(comms, key=len, reverse=True)

    def _it_summary(comms, name):
        n2c, _ = _partition_to_labels(G_it_gcc, comms)
        return {
            "method": name,
            "n_communities": int(len(comms)),
            "modularity_unweighted": round(float(nx.community.modularity(G_it_gcc, comms, weight=None)), 4),
            "modularity_weighted": round(float(nx.community.modularity(G_it_gcc, comms, weight="weight")), 4),
            "communities_iata": [
                sorted([G_it_gcc.nodes[x]["iata"] for x in c]) for c in comms
            ],
            "communities_cities": [
                sorted([f"{G_it_gcc.nodes[x]['iata']} ({G_it_gcc.nodes[x]['city']})" for x in c]) for c in comms
            ],
            "node_to_comm": n2c,
        }

    return {
        "global": {
            "louvain_weighted": res_louvain_w,
            "louvain_unweighted": res_louvain_u,
            "greedy_weighted": res_greedy_w,
            "greedy_unweighted": res_greedy_u,
        },
        "italy": {
            "louvain": _it_summary(it_louvain, "Louvain"),
            "greedy": _it_summary(it_greedy, "Greedy Modularity"),
            "girvan_newman": _it_summary(best_gn_comms, "Girvan-Newman"),
            "girvan_newman_curve": gn_curve,
        },
    }
