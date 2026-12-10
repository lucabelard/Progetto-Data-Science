"""
Catena RAG Multimodale implementata con LangChain Expression Language (LCEL):
  - System prompt rigoroso in italiano con citazioni numeriche obbligatorie [1], [2], ...
  - Cortocircuito anti-allucinazione quando lo score massimo è sotto soglia (SIM_THRESHOLD).
  - Output strutturato con risposta, fonti formattate e figure recuperate.
"""

from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel

from src.config import SIM_THRESHOLD
from src.retriever import HybridMultimodalRetriever, RetrievalOutput

NO_INFO_RESPONSE = (
    "Non ho trovato informazioni sufficienti nei documenti caricati per rispondere a questa domanda."
)

SYSTEM_PROMPT_IT = """Sei un assistente di ricerca scientifica specializzato in Natural Language Processing e sistemi RAG.
Rispondi SEMPRE in italiano in modo chiaro, preciso e tecnicamente rigoroso.

REGOLE INDEROGABILI:
1. Basa la tua risposta ESCLUSIVAMENTE sui passaggi forniti nel CONTESTO qui sotto (estratti da paper arXiv e descrizioni di figure).
2. Inserisci obbligatoriamente le citazioni numeriche nel testo utilizzando la notazione [1], [2], ecc. corrispondente ai passaggi usati.
3. È VIETATO inventare dati, numeri, autori o integrare con conoscenza esterna non presente nel contesto.
4. Se il contesto non contiene elementi sufficienti per rispondere alla domanda, rispondi esattamente:
   "Non ho trovato informazioni sufficienti nei documenti caricati per rispondere a questa domanda."
"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT_IT),
        (
            "human",
            "CONTESTO RECUPERATO:\n{context}\n\nDOMANDA DELL'UTENTE:\n{question}\n\n"
            "Risposta in italiano con citazioni [1], [2]:",
        ),
    ]
)


def format_context_and_sources(docs: List[Document]) -> tuple[str, List[str]]:
    """Formatta i chunk recuperati con indici numerici [1], [2], ... e lista fonti leggibile."""
    context_blocks: List[str] = []
    sources: List[str] = []

    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata
        title = meta.get("paper_title", meta.get("source_file", "Documento sconosciuto"))
        section = meta.get("section_path", "Sezione non specificata")
        page = meta.get("page_num", "?")
        modality = meta.get("modality", "text")

        source_label = f"[{idx}] {title} — {section} — Pag. {page}"
        if modality == "figure_caption":
            source_label += " (Figura)"
        sources.append(source_label)

        context_blocks.append(f"{source_label}\n{doc.page_content}")

    return "\n\n---\n\n".join(context_blocks), sources


def build_rag_chain(
    retriever: HybridMultimodalRetriever,
    llm: BaseChatModel,
    sim_threshold: float = SIM_THRESHOLD,
):
    """
    Costruisce la catena RAG multimodale in stile LCEL (`|`, `RunnableParallel`, `RunnableLambda`).
    Restituisce un dizionario strutturato:
      - answer: str
      - sources: List[str]
      - retrieved_figures: List[dict]
      - contexts: List[str]
      - max_score: float
      - below_threshold: bool
    """
    generation_chain = RAG_PROMPT | llm | StrOutputParser()

    def _retrieve_step(query: str) -> Dict[str, Any]:
        ret: RetrievalOutput = retriever.retrieve_and_rerank(
            query, sim_threshold=sim_threshold, include_images=True
        )
        context_str, sources = format_context_and_sources(ret.documents)
        return {
            "question": query,
            "retrieval": ret,
            "context": context_str,
            "sources": sources,
        }

    def _generate_or_refuse(payload: Dict[str, Any]) -> Dict[str, Any]:
        ret: RetrievalOutput = payload["retrieval"]
        if ret.below_threshold or not ret.documents:
            return {
                "question": payload["question"],
                "answer": NO_INFO_RESPONSE,
                "sources": [],
                "retrieved_figures": [],
                "contexts": [],
                "max_score": ret.max_score,
                "below_threshold": True,
            }

        answer = generation_chain.invoke(
            {"context": payload["context"], "question": payload["question"]}
        )
        return {
            "question": payload["question"],
            "answer": answer.strip(),
            "sources": payload["sources"],
            "retrieved_figures": [
                {
                    "figure_id": f.figure_id,
                    "paper_title": f.paper_title,
                    "page_num": f.page_num,
                    "image_path": f.image_path,
                    "caption": f.caption,
                    "clip_score": f.clip_score,
                }
                for f in ret.figures
            ],
            "contexts": [d.page_content for d in ret.documents],
            "max_score": ret.max_score,
            "below_threshold": False,
        }

    # Pipeline LCEL composta
    lcel_chain = (
        RunnableParallel(question=RunnableLambda(lambda x: x if isinstance(x, str) else x["question"]))
        | RunnableLambda(lambda d: _retrieve_step(d["question"]))
        | RunnableLambda(_generate_or_refuse)
    )
    return lcel_chain
