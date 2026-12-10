"""
Estrazione multimodale dai PDF scientifici tramite PyMuPDF (fitz):
  1. Testo strutturato con normalizzazione UTF-8, rimozione sillabazioni, filtro header/footer
     e ricostruzione della gerarchia di sezione (`section_path`).
  2. Figure (immagini raster + grafici vettoriali) con fusione dei riquadri vicini,
     filtro area minima (2.5% pagina), rendering PNG a 150 DPI e rilevamento didascalie.
"""

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from src.config import DATA_PDF_DIR, FIGURES_DIR, MIN_FIG_AREA_FRAC, ensure_directories
from src.download_papers import PAPER_META_BY_FILE

CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.?)\s*\d+[\s:.\-]", re.IGNORECASE)
SECTION_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\s+[A-Z]")


@dataclass
class ExtractedSection:
    source_file: str
    paper_title: str
    page_num: int
    section_path: str
    text: str


@dataclass
class ExtractedFigure:
    figure_id: str
    source_file: str
    paper_title: str
    page_num: int
    image_path: str
    caption: str
    bbox: Tuple[float, float, float, float]


@dataclass
class ExtractionResult:
    sections: List[ExtractedSection] = field(default_factory=list)
    figures: List[ExtractedFigure] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Corregge artefatti UTF-8, rimuove sillabazioni a fine riga e normalizza spazi."""
    if not text:
        return ""
    # Tentativo di recupero mojibake comune (latin1 -> utf-8) solo se rilevato
    if "Ã" in text or "â€" in text:
        try:
            text = text.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    # Rimozione sillabazioni a fine riga
    text = re.sub(r"-\s*\n\s*", "", text)
    # Normalizzazione spazi e newline
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def merge_rects(rects: List[fitz.Rect], tol: float = 15.0) -> List[fitz.Rect]:
    """Unisce ricorsivamente bounding box vicini entro una tolleranza `tol` (pt)."""
    if not rects:
        return []
    merged = [fitz.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out: List[fitz.Rect] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = fitz.Rect(merged[i])
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                expanded = fitz.Rect(cur.x0 - tol, cur.y0 - tol, cur.x1 + tol, cur.y1 + tol)
                if expanded.intersects(merged[j]):
                    cur.include_rect(merged[j])
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out
    return merged


def estimate_body_font_size(doc: fitz.Document) -> float:
    """Stima la dimensione mediana del font del corpo testo nel documento."""
    sizes: List[float] = []
    sample_pages = min(len(doc), 8)
    for pno in range(sample_pages):
        page_dict = doc[pno].get_text("dict")
        for blk in page_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if len(txt) >= 15:
                        sizes.append(round(float(span.get("size", 10.0)), 1))
    return statistics.median(sizes) if sizes else 10.0


def find_nearest_caption(fig_rect: fitz.Rect, text_blocks: List[Tuple[fitz.Rect, str]]) -> str:
    """Cerca una didascalia (`Figure X:` / `Fig. X:`) subito sotto o sopra il bounding box."""
    best_caption = ""
    best_dist = 140.0

    for brect, btext in text_blocks:
        if not CAPTION_RE.match(btext):
            continue
        # Verifica sovrapposizione orizzontale
        horiz_overlap = min(fig_rect.x1, brect.x1) - max(fig_rect.x0, brect.x0)
        if horiz_overlap < -40:
            continue
        # Distanza verticale (preferenza sotto la figura, poi sopra)
        if brect.y0 >= fig_rect.y1 - 15:
            dist = abs(brect.y0 - fig_rect.y1)
        elif fig_rect.y0 >= brect.y1 - 15:
            dist = abs(fig_rect.y0 - brect.y1) + 20.0
        else:
            continue

        if dist < best_dist:
            best_dist = dist
            best_caption = normalize_text(btext)

    return best_caption


def update_section_stack(stack: List[Tuple[int, str]], heading: str) -> str:
    """Aggiorna la gerarchia `section_path` in base alla numerazione (es. 3 vs 3.2)."""
    m = SECTION_NUM_RE.match(heading)
    if m:
        level = m.group(1).count(".") + 1
    else:
        level = 1
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, heading))
    return " > ".join(h for _, h in stack)


def extract_pdf(
    pdf_path: Path,
    figures_dir: Path = FIGURES_DIR,
    min_fig_area_frac: float = MIN_FIG_AREA_FRAC,
    dpi: int = 150,
) -> ExtractionResult:
    """Estrae sezioni testuali gerarchiche e figure (raster + vettoriali) da un singolo PDF."""
    ensure_directories()
    doc = fitz.open(pdf_path)
    meta = PAPER_META_BY_FILE.get(pdf_path.name, {})
    paper_title = meta.get("title") or (doc.metadata.get("title") or pdf_path.stem)
    doc_id = pdf_path.stem.split("_")[0]

    body_size = estimate_body_font_size(doc)
    section_stack: List[Tuple[int, str]] = []
    current_section_path = "Abstract / Introduction"
    result = ExtractionResult()

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1
        page_rect = page.rect
        page_area = max(page_rect.width * page_rect.height, 1.0)

        # --- 1. Estrazione blocchi di testo con gerarchia sezioni ---
        page_dict = page.get_text("dict")
        text_blocks_for_captions: List[Tuple[fitz.Rect, str]] = []
        page_section_buffers: Dict[str, List[str]] = {}

        for blk in page_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            brect = fitz.Rect(blk["bbox"])
            # Filtra header e footer nei margini superiore e inferiore
            if brect.y0 < 50 or brect.y1 > (page_rect.height - 50):
                continue

            lines_text: List[str] = []
            max_span_size = 0.0
            is_bold = False
            for line in blk.get("lines", []):
                ltxt = "".join(span.get("text", "") for span in line.get("spans", []))
                if ltxt.strip():
                    lines_text.append(ltxt)
                for span in line.get("spans", []):
                    if span.get("text", "").strip():
                        max_span_size = max(max_span_size, float(span.get("size", 0.0)))
                        if int(span.get("flags", 0)) & 16:
                            is_bold = True

            raw_block = "\n".join(lines_text)
            clean_block = normalize_text(raw_block)
            if not clean_block:
                continue

            text_blocks_for_captions.append((brect, clean_block))

            # Rilevamento titolo di sezione (font più grande del corpo o grassetto con numerazione)
            looks_like_heading = (
                len(clean_block) <= 110
                and not CAPTION_RE.match(clean_block)
                and (
                    (max_span_size > body_size * 1.12 and (is_bold or SECTION_NUM_RE.match(clean_block)))
                    or (is_bold and SECTION_NUM_RE.match(clean_block))
                )
            )
            if looks_like_heading:
                current_section_path = update_section_stack(section_stack, clean_block)
                continue

            page_section_buffers.setdefault(current_section_path, []).append(clean_block)

        for sec_path, paragraphs in page_section_buffers.items():
            joined = "\n".join(paragraphs).strip()
            if len(joined) >= 40:
                result.sections.append(
                    ExtractedSection(
                        source_file=pdf_path.name,
                        paper_title=paper_title,
                        page_num=page_num,
                        section_path=sec_path,
                        text=joined,
                    )
                )

        # --- 2. Estrazione figure (raster + grafici vettoriali) ---
        candidate_rects: List[fitz.Rect] = []

        # 2a. Immagini raster
        for img_info in page.get_image_info(xrefs=True):
            bbox = img_info.get("bbox")
            if bbox:
                r = fitz.Rect(bbox) & page_rect
                if r.width > 20 and r.height > 20:
                    candidate_rects.append(r)

        # 2b. Grafici vettoriali (diagrammi, architetture, plot)
        try:
            for drect in page.cluster_drawings():
                r = fitz.Rect(drect) & page_rect
                if r.width > 40 and r.height > 40:
                    candidate_rects.append(r)
        except Exception:
            pass

        merged_rects = merge_rects(candidate_rects, tol=15.0)
        fig_idx = 0
        for r in merged_rects:
            # Scarta header/footer, elementi troppo piccoli (<2.5% area) o bande intera pagina
            area_frac = (r.width * r.height) / page_area
            if area_frac < min_fig_area_frac or area_frac > 0.85:
                continue
            if r.y1 < 60 or r.y0 > (page_rect.height - 60):
                continue

            caption = find_nearest_caption(r, text_blocks_for_captions)
            # Per evitare falsi positivi di tabelle/box di testo senza didascalia "Figure",
            # manteniamo sempre figure con didascalia oppure aree chiaramente visive (>= 6% pagina)
            if not caption and area_frac < 0.06:
                continue

            fig_idx += 1
            fig_id = f"{doc_id}_p{page_num}_fig{fig_idx}"
            out_png = figures_dir / f"{fig_id}.png"
            clip_rect = fitz.Rect(
                max(0, r.x0 - 4),
                max(0, r.y0 - 4),
                min(page_rect.width, r.x1 + 4),
                min(page_rect.height, r.y1 + 4),
            )
            pix = page.get_pixmap(clip=clip_rect, dpi=dpi)
            pix.save(str(out_png))

            result.figures.append(
                ExtractedFigure(
                    figure_id=fig_id,
                    source_file=pdf_path.name,
                    paper_title=paper_title,
                    page_num=page_num,
                    image_path=str(out_png),
                    caption=caption,
                    bbox=(round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)),
                )
            )

    doc.close()
    return result


def extract_all_pdfs(pdf_dir: Path = DATA_PDF_DIR) -> ExtractionResult:
    """Estrae testo strutturato e figure da tutti i PDF presenti in `data/pdf/`."""
    combined = ExtractionResult()
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"Nessun PDF trovato in {pdf_dir}. Esegui prima: python -m src.download_papers"
        )

    for pdf_path in pdf_files:
        res = extract_pdf(pdf_path)
        combined.sections.extend(res.sections)
        combined.figures.extend(res.figures)
        print(
            f"[EXTRACT] {pdf_path.name}: {len(res.sections)} sezioni testuali, "
            f"{len(res.figures)} figure estratte"
        )

    print(
        f"\nEstrazione completata: {len(combined.sections)} blocchi di sezione, "
        f"{len(combined.figures)} figure PNG totali."
    )
    return combined


if __name__ == "__main__":
    extract_all_pdfs()
