"""
Caricamento, pulizia (ETL) e costruzione dei grafi OpenFlights su 3 scale:
Globale, Europea (con layer Legacy vs Low-Cost) e Italiana.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import networkx as nx

from .config import RAW_DIR, OUTPUTS_DIR, EUROPE_COUNTRIES, MACRO_REGION_MAP


def load_raw_tables():
    """Carica nodes.csv ed edges.csv normalizzando i nomi colonna (# e spazi)."""
    nodes = pd.read_csv(RAW_DIR / "nodes.csv")
    nodes.columns = [c.lstrip("# ").strip() for c in nodes.columns]

    edges = pd.read_csv(RAW_DIR / "edges.csv")
    edges.columns = [c.lstrip("# ").strip() for c in edges.columns]

    # Pulizia stringhe principali
    for col in ["name", "city", "country", "IATA/FAA", "ICAO", "DST"]:
        if col in nodes.columns:
            nodes[col] = nodes[col].astype(str).str.strip()

    nodes["macro_region"] = nodes["country"].map(MACRO_REGION_MAP)
    unmapped = nodes[nodes["macro_region"].isna()]["country"].unique().tolist()
    if unmapped:
        raise ValueError(f"Paesi non mappati in MACRO_REGION_MAP: {unmapped}")

    return nodes, edges


def clean_edges(edges: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Rimuove self-loop e voli con scalo (stops > 0), mantenendo tutte le rotte dirette fisiche
    e registrando un audit completo per la documentazione del Capitolo 1.
    """
    n_raw = len(edges)
    self_loops = edges[edges["source"] == edges["target"]]
    n_self_loops = len(self_loops)

    no_self = edges[edges["source"] != edges["target"]].copy()
    stops_rows = no_self[no_self["stops"] > 0]
    n_stops = len(stops_rows)

    clean = no_self[no_self["stops"] == 0].copy()

    n_codeshare = int((clean["codeshare"] == 1).sum())
    n_direct_rows = int((clean["codeshare"] == 0).sum())

    all_pairs = set(zip(clean["source"], clean["target"]))
    direct_pairs = set(
        zip(
            clean.loc[clean["codeshare"] == 0, "source"],
            clean.loc[clean["codeshare"] == 0, "target"],
        )
    )
    codeshare_only_pairs = all_pairs - direct_pairs

    audit = {
        "raw_edges": int(n_raw),
        "removed_self_loops": int(n_self_loops),
        "self_loop_nodes": [int(x) for x in self_loops["source"].unique()],
        "removed_stops_gt0": int(n_stops),
        "clean_multiedges": int(len(clean)),
        "clean_direct_rows": int(n_direct_rows),
        "clean_codeshare_rows": int(n_codeshare),
        "codeshare_pct": round(100.0 * n_codeshare / len(clean), 2),
        "unique_directed_pairs": int(len(all_pairs)),
        "direct_only_pairs": int(len(direct_pairs)),
        "codeshare_only_pairs": int(len(codeshare_only_pairs)),
        "unique_airlines_clean": int(clean["airline"].nunique()),
        "equipment_missing": int(clean["equipment"].isna().sum()),
    }
    return clean, audit


def build_graphs(nodes: pd.DataFrame, edges_clean: pd.DataFrame) -> Dict[str, Any]:
    """
    Costruisce:
    - G_dir (DiGraph globale pesato con weight operativo depurato + weight_total + distance)
    - G_undir (Graph globale non diretto)
    - G_gcc_dir (Giant Weakly Connected Component diretta) e G_scc_dir (Giant SCC)
    - G_gcc_undir (Giant Connected Component non diretta)
    - G_eu_dir, G_eu_undir (sottografo Europeo)
    - G_it_dir, G_it_undir, G_it_gcc (sottografo Italiano)
    - G_eu_ryanair, G_eu_lufthansa, G_eu_airfrance (confronto point-to-point vs hub-and-spoke)
    """
    # Aggregazione vettorializzata per coppia diretta (source, target)
    edges_clean = edges_clean.copy()
    edges_clean["is_direct"] = (edges_clean["codeshare"] == 0).astype(int)
    edges_clean["is_codeshare"] = (edges_clean["codeshare"] == 1).astype(int)

    agg = (
        edges_clean.groupby(["source", "target"], as_index=False)
        .agg(
            weight_total=("airline", "size"),
            n_direct=("is_direct", "sum"),
            n_codeshare=("is_codeshare", "sum"),
            n_airlines=("airline", "nunique"),
            distance=("distance", "mean"),
        )
    )
    agg["codeshare_only"] = (agg["n_direct"] == 0).astype(int)
    agg["weight"] = np.maximum(agg["n_direct"].values, 1).astype(int)

    G_dir = nx.DiGraph(name="OpenFlights_Global_Directed")
    for _, r in nodes.iterrows():
        iata = r["IATA/FAA"]
        label = iata if (iata and iata != "\\N" and iata != "nan") else f"ID{int(r['index'])}"
        G_dir.add_node(
            int(r["index"]),
            airport_id=int(r["id"]),
            name=r["name"],
            city=r["city"],
            country=r["country"],
            iata=label,
            icao=r["ICAO"],
            lat=float(r["latitude"]),
            lon=float(r["longitude"]),
            altitude=float(r["altitude"]),
            timezone=float(r["timezone"]),
            dst=r["DST"],
            macro_region=r["macro_region"],
        )

    for _, r in agg.iterrows():
        G_dir.add_edge(
            int(r["source"]),
            int(r["target"]),
            weight=int(r["weight"]),
            weight_total=int(r["weight_total"]),
            n_direct=int(r["n_direct"]),
            n_codeshare=int(r["n_codeshare"]),
            n_airlines=int(r["n_airlines"]),
            codeshare_only=bool(r["codeshare_only"]),
            distance=float(r["distance"]),
        )

    # Costruzione proiezione non diretta aggregando in modo trasparente (somma tratte sulle 2 direzioni / 2 o somma)
    # Qui definiamo weight_undir = somma dei pesi diretti nelle due direzioni (capacita' bidirezionale)
    # e weight_avg = media (coerente con peso operativo di corridoio).
    G_undir = nx.Graph(name="OpenFlights_Global_Undirected")
    G_undir.add_nodes_from(G_dir.nodes(data=True))
    for u, v, d in G_dir.edges(data=True):
        if G_undir.has_edge(u, v):
            ed = G_undir[u][v]
            ed["weight"] += d["weight"]
            ed["weight_total"] += d["weight_total"]
            ed["bidirectional"] = True
            ed["distance"] = 0.5 * (ed["distance"] + d["distance"])
        else:
            G_undir.add_edge(
                u,
                v,
                weight=int(d["weight"]),
                weight_total=int(d["weight_total"]),
                distance=float(d["distance"]),
                bidirectional=False,
            )

    # Componenti giganti globali
    largest_wcc = max(nx.weakly_connected_components(G_dir), key=len)
    largest_scc = max(nx.strongly_connected_components(G_dir), key=len)
    G_gcc_dir = G_dir.subgraph(largest_wcc).copy()
    G_scc_dir = G_dir.subgraph(largest_scc).copy()
    G_gcc_undir = G_undir.subgraph(largest_wcc).copy()

    # Sottografo Europeo (paesi in EUROPE_COUNTRIES)
    eu_nodes = [n for n, d in G_dir.nodes(data=True) if d["country"] in EUROPE_COUNTRIES]
    G_eu_dir = G_dir.subgraph(eu_nodes).copy()
    G_eu_undir = G_undir.subgraph(eu_nodes).copy()
    eu_gcc_nodes = max(nx.connected_components(G_eu_undir), key=len)
    G_eu_gcc = G_eu_undir.subgraph(eu_gcc_nodes).copy()

    # Sottografo Italiano
    it_nodes = [n for n, d in G_dir.nodes(data=True) if d["country"] == "Italy"]
    G_it_dir = G_dir.subgraph(it_nodes).copy()
    G_it_undir = G_undir.subgraph(it_nodes).copy()
    it_gcc_nodes = max(nx.connected_components(G_it_undir), key=len)
    G_it_gcc = G_it_undir.subgraph(it_gcc_nodes).copy()

    # Sottografi di compagnia in Europa: Ryanair (FR), Lufthansa (LH), Air France (AF)
    eu_set = set(eu_nodes)
    airline_graphs = {}
    for code, label in [("FR", "Ryanair"), ("LH", "Lufthansa"), ("AF", "Air_France")]:
        sub_e = edges_clean[
            (edges_clean["airline"] == code)
            & (edges_clean["source"].isin(eu_set))
            & (edges_clean["target"].isin(eu_set))
        ]
        # Per le compagnie usiamo preferibilmente rotte dirette (codeshare==0) per vedere la vera rete operativa
        sub_e_op = sub_e[sub_e["codeshare"] == 0]
        if len(sub_e_op) < 20:
            sub_e_op = sub_e
        Ga = nx.Graph(name=f"EU_{label}")
        used_nodes = set(sub_e_op["source"]).union(set(sub_e_op["target"]))
        for n in used_nodes:
            Ga.add_node(int(n), **G_dir.nodes[int(n)])
        for _, r in sub_e_op.iterrows():
            u, v = int(r["source"]), int(r["target"])
            if Ga.has_edge(u, v):
                Ga[u][v]["weight"] += 1
            else:
                Ga.add_edge(u, v, weight=1, distance=float(r["distance"]))
        airline_graphs[code] = Ga

    return {
        "G_dir": G_dir,
        "G_undir": G_undir,
        "G_gcc_dir": G_gcc_dir,
        "G_scc_dir": G_scc_dir,
        "G_gcc_undir": G_gcc_undir,
        "G_eu_dir": G_eu_dir,
        "G_eu_undir": G_eu_undir,
        "G_eu_gcc": G_eu_gcc,
        "G_it_dir": G_it_dir,
        "G_it_undir": G_it_undir,
        "G_it_gcc": G_it_gcc,
        "airlines_eu": airline_graphs,
        "agg_edges": agg,
    }


def save_bundle(bundle: Dict[str, Any], filename: str = "graphs_bundle.pkl") -> Path:
    path = OUTPUTS_DIR / filename
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_bundle(filename: str = "graphs_bundle.pkl") -> Dict[str, Any]:
    path = OUTPUTS_DIR / filename
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(data: Dict[str, Any], filename: str) -> Path:
    path = OUTPUTS_DIR / filename

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, set):
            return list(o)
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_default)
    return path


def load_json(filename: str) -> Dict[str, Any]:
    with open(OUTPUTS_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)
