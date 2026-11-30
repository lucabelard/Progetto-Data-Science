"""
Script di verifica automatica per il progetto SNA OpenFlights:
1. Integrità dei JSON numerici (stats_ch1..5.json) e assenza di NaN/Infinity.
2. Presenza e dimensione valida di tutte le 24 figure + logo copertina.
3. Audit automatico dei file LaTeX rispetto a regole_tesi.md:
   - Nessun residuo Markdown (**...**) nei file .tex
   - Nessun plurale inglese vietato nel testo discorsivo
   - Nessuna maiuscola impropria dopo i due punti (:)
   - Ogni figura, tabella e listato possiede caption maiuscola, label univoca e riferimento \ref{}
"""

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Parte_3_SNA" / "outputs"
REL_DIR = ROOT / "Relazione Social Network Analysis"

EXPECTED_FIGURES = {
    1: [
        "fig01_mappa_rete_globale.png",
        "fig02_distribuzione_pesi_e_codeshare.png",
        "fig03_confronto_tre_scale.png",
    ],
    2: [
        "fig04_distribuzione_gradi_powerlaw_ccdf.png",
        "fig05_curva_pareto_concentrazione.png",
        "fig06_mappa_europa_legacy_vs_lowcost.png",
        "fig07_sottografo_italia_geo_vs_spring.png",
        "fig08_eccentricita_centro_periferia.png",
    ],
    3: [
        "fig09_mappa_degree_e_betweenness_globale.png",
        "fig10_distribuzioni_centralita.png",
        "fig11_top15_centralita_confronto.png",
        "fig12_gpg_sensibilita_delta.png",
        "fig13_scatter_degree_vs_betweenness_anomalie.png",
        "fig14_centralita_sottografo_italia.png",
    ],
    4: [
        "fig15_triad_census_e_clustering.png",
        "fig16_kcore_e_main_core.png",
        "fig17_clique_distribuzione_e_massima.png",
        "fig18_ego_network_tre_archetipi.png",
        "fig19_community_globale_louvain_vs_geografia.png",
        "fig20_community_italia_confronto_algoritmi.png",
    ],
    5: [
        "fig21_resilienza_disruption_curve.png",
        "fig22_resilienza_mappa_impatto.png",
        "fig23_sir_superdiffusore_vs_periferia.png",
        "fig24_sir_quarantena_mirata.png",
    ],
}

FORBIDDEN_PLURALS = [
    "hubs", "bridges", "cliques", "communities", "features", "datasets",
    "layouts", "codeshares", "alters", "records", "files", "scripts",
    "layers", "clusters", "nodes", "edges", "packages", "hubs", "spokes",
    "patterns", "benchmarks", "outliers", "rankings", "scores", "paths",
]

ALLOWED_AFTER_COLON = {
    # Nomi propri / codici IATA / acronimi legittimi dopo :
    "Nord", "Europa", "Asia", "America", "Africa", "Oceania", "Medio",
    "Amsterdam", "Francoforte", "Parigi", "Londra", "Roma", "Ancona",
    "Toronto", "Dallas", "Chicago", "Atlanta", "Denver", "Los", "Mosca",
    "Pechino", "Dubai", "Istanbul", "Anchorage", "Rimini", "Marina",
    "Lufthansa", "Ryanair", "Air", "Louvain", "Greedy", "Girvan",
    "OpenFlights", "NetworkX", "Python", "Italia", "Stati", "Sud", "Cina",
    "Alaska", "Canada", "Bolzano", "Lampedusa", "Cagliari", "Catania", "Bari",
    "Palermo", "Trapani", "Milano", "Venezia", "New", "San", "Sydney",
    "Brisbane", "Bogotà", "Johannesburg", "Singapore", "Hong", "Seul",
    "GPG", "SIR", "NMI", "ARI", "CCDF", "WCC", "SCC", "GCC", "IATA", "ICAO",
    "AMS", "FRA", "CDG", "LHR", "DXB", "ATL", "ORD", "DFW", "DEN", "LAX",
    "PEK", "PVG", "ISL", "DME", "ANC", "YYZ", "FCO", "MXP", "LIN", "BGY",
    "AOI", "CAG", "CTA", "PMO", "BRI", "NAP", "VCE", "BZO", "LMP", "RMI", "EBA",
    "JFK", "GRU", "SYD", "BNE", "BOG", "JNB", "C0", "C1", "C2", "C3", "C4", "C5",
    "C6", "C7", "C8", "C9", "Figura", "Tabella", "Listato", "Main",
}


def check_no_nan(obj, path=""):
    errors = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        errors.append(f"NaN/Inf in {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errors.extend(check_no_nan(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errors.extend(check_no_nan(v, f"{path}[{i}]"))
    return errors


def strip_code_envs(tex: str) -> str:
    """Rimuove blocchi carbonwindow, comandi tecnici e commenti per controllare solo il testo."""
    tex = re.sub(r"\\begin\{carbonwindow\}.*?\\end\{carbonwindow\}", " ", tex, flags=re.S)
    tex = re.sub(r"%.*", "", tex)
    tex = re.sub(r"\\(label|ref|includegraphics|texttt|cite|textcolor|rowcolor)\{[^}]*\}", " ", tex)
    return tex


def main():
    issues = []
    print("=== VERIFICA 1: JSON E INVARIANTI NUMERICI ===")
    for i in range(1, 6):
        jp = OUT_DIR / f"stats_ch{i}.json"
        if not jp.exists():
            issues.append(f"Manca {jp.name}")
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        nan_errs = check_no_nan(data, jp.name)
        issues.extend(nan_errs)
        print(f"  [OK] {jp.name} valido (zero NaN/Inf)")

    ch1 = json.loads((OUT_DIR / "stats_ch1.json").read_text(encoding="utf-8"))
    assert ch1["nodes_total"] == 3214
    assert ch1["edge_audit"]["removed_self_loops"] == 1
    assert ch1["edge_audit"]["removed_stops_gt0"] == 11
    assert ch1["edge_audit"]["unique_directed_pairs"] == 36906
    assert ch1["edge_audit"]["codeshare_only_pairs"] == 3052
    print("  [OK] Invarianti ETL confermati (3.214 nodi, 36.906 archi dir., 3.052 codeshare-only)")

    print("\n=== VERIFICA 2: FIGURE E LOGO ===")
    logo = REL_DIR / "logo_openflights_sna.png"
    if not logo.exists() or logo.stat().st_size < 10_000:
        issues.append("Logo copertina mancante o vuoto")
    else:
        print(f"  [OK] {logo.name} ({logo.stat().st_size // 1024} KB)")

    total_figs = 0
    for ch, flist in EXPECTED_FIGURES.items():
        for fname in flist:
            fp = REL_DIR / f"capitolo{ch}" / "img" / fname
            if not fp.exists() or fp.stat().st_size < 15_000:
                issues.append(f"Figura mancante o corrotta: capitolo{ch}/img/{fname}")
            else:
                total_figs += 1
    print(f"  [OK] {total_figs}/24 figure presenti e valide")

    print("\n=== VERIFICA 3: AUDIT REGOLE_TESI.MD SU LATEX ===")
    for ch in range(1, 6):
        tp = REL_DIR / f"capitolo{ch}" / f"capitolo{ch}.tex"
        raw = tp.read_text(encoding="utf-8")

        # 3a) Controllo residui Markdown **...**
        if "**" in raw:
            issues.append(f"capitolo{ch}.tex contiene residui Markdown '**'")

        # 3b) Controllo label -> ref e caption maiuscola
        labels = re.findall(r"\\label\{((?:fig|tab|lst):[^}]+)\}", raw)
        refs = set(re.findall(r"\\ref\{((?:fig|tab|lst):[^}]+)\}", raw))
        for lb in labels:
            if lb not in refs:
                issues.append(f"capitolo{ch}.tex: label '{lb}' mai citata con \\ref{{}}")

        captions = re.findall(r"\\caption(?:of\{lstlisting\})?\{([^}]+)\}", raw)
        for cap in captions:
            clean_cap = cap.strip()
            if clean_cap and not clean_cap[0].isupper():
                issues.append(f"capitolo{ch}.tex: caption non inizia con maiuscola: '{clean_cap[:50]}'")

        # 3c) Controllo plurali inglesi vietati nel testo discorsivo
        prose = strip_code_envs(raw)
        for word in FORBIDDEN_PLURALS:
            if re.search(rf"\b{word}\b", prose, flags=re.IGNORECASE):
                issues.append(f"capitolo{ch}.tex: possibile plurale inglese vietato '{word}'")

        # 3d) Controllo maiuscola dopo due punti (:)
        for m in re.finditer(r":\s+([A-ZÀÈÉÌÒÙ][A-Za-zÀ-ÿ0-9]*)", prose):
            tok = m.group(1)
            if tok not in ALLOWED_AFTER_COLON:
                issues.append(f"capitolo{ch}.tex: maiuscola sospetta dopo ':' -> ': {tok}'")

        print(f"  [CHECK] capitolo{ch}.tex -> {len(labels)} elementi etichettati ({len(refs)} citati)")

    print("\n=== RIEPILOGO VERIFICA ===")
    if issues:
        print(f"TROVATI {len(issues)} AVVISI/ERRORI:")
        for iss in issues:
            print("  [!] " + iss)
        sys.exit(1)
    else:
        print("TUTTI I CONTROLLI SUPERATI CON ZERO ERRORI!")


if __name__ == "__main__":
    main()
