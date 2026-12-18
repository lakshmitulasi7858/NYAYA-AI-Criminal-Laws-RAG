import time
import numpy as np
import re
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from query_router import (
    is_query_in_scope,
    OUT_OF_SCOPE_MESSAGE
)

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue
)

from langchain_qdrant import (
    QdrantVectorStore,
    RetrievalMode,
    FastEmbedSparse
)

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model

from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# 1. ENVIRONMENT AND SECTION MAPPINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

load_dotenv(BASE_DIR / "secrets.env")

PROCESSED_DIR = BASE_DIR / "Data" / "processed"

mappings_path = PROCESSED_DIR / "section_mappings.json"

SECTION_MAPPINGS = json.loads(
    mappings_path.read_text(encoding="utf-8")
)

print("Section mappings loaded successfully!")

if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found!")


# --------------------------------------------------
# 2. EMBEDDING MODEL
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 4
    }
)

print("BGE-M3 embeddings loaded successfully!")


# --------------------------------------------------
# 3. QDRANT DATABASE
# --------------------------------------------------

QDRANT_DIR = str(BASE_DIR / "qdrant_db_cloud")
collection_name = "indian_criminal_laws_hybrid"

client = QdrantClient(path=QDRANT_DIR)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

qdrant_hybrid = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse"
)

print("Qdrant database connected!")

print(
    "Indexed points:",
    client.count(collection_name=collection_name).count
)


# --------------------------------------------------
# 4. GEMINI MODEL
# --------------------------------------------------

llm = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    temperature=0.1
)

print("Gemini model loaded successfully!")


# --------------------------------------------------
# 5. CROSS ENCODER
# --------------------------------------------------

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Cross-Encoder loaded successfully!")


def rerank_docs(question, docs, top_k=5):

    if not docs:
        return []

    pairs = [
        (question, doc.page_content)
        for doc in docs
    ]

    scores = reranker.predict(pairs)

    ranked_docs = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True
    )

    return [
        doc
        for score, doc in ranked_docs[:top_k]
    ]


# --------------------------------------------------
# 6. HYBRID RRF SEARCH
# --------------------------------------------------

def rrf_search(query, limit=10):

    dense_vector = embeddings.embed_query(query)

    results = client.query_points(
        collection_name=collection_name,

        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=20
            ),

            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="Qdrant/bm25"
                ),
                using="sparse",
                limit=20
            )
        ],

        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),

        limit=limit,
        with_payload=True
    )

    documents = []

    for point in results.points:

        payload = point.payload or {}

        documents.append(
            Document(
                page_content=payload.get("page_content", ""),
                metadata=payload.get("metadata", {})
            )
        )

    return documents


# --------------------------------------------------
# 7. QUERY PLANNER
# --------------------------------------------------

class SubQueries(BaseModel):

    queries: list[str] = Field(
        description=(
            "2 to 4 standalone legal search queries covering "
            "BNS, BNSS and BSA 2023."
        )
    )


query_planner = llm.with_structured_output(SubQueries)

base_retriever = qdrant_hybrid.as_retriever(
    search_kwargs={"k": 4}
)


# --------------------------------------------------
# 8. LEGACY SECTION MAPPING
# --------------------------------------------------

def resolve_sections(query: str):

    legacy_patterns = [

        (
            r"\b(?:IPC|Indian Penal Code)\s*"
            r"(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
            "IPC_to_BNS"
        ),

        (
            r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)"
            r"\s*(?:of\s+)?(?:the\s+)?IPC\b",
            "IPC_to_BNS"
        ),

        (
            r"\b(?:CrPC|Cr\.P\.C\.?|Code of Criminal Procedure)"
            r"\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
            "CrPC_to_BNSS"
        ),

        (
            r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)"
            r"\s*(?:of\s+)?(?:the\s+)?CrPC\b",
            "CrPC_to_BNSS"
        ),

        (
            r"\b(?:IEA|Evidence Act|Indian Evidence Act)"
            r"\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
            "IEA_to_BSA"
        ),

        (
            r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)"
            r"\s*(?:of\s+)?(?:the\s+)?"
            r"(?:IEA|Evidence Act|Indian Evidence Act)\b",
            "IEA_to_BSA"
        )
    ]

    found_notes = []
    targets = []
    seen = set()

    for pattern, map_key in legacy_patterns:

        for match in re.finditer(
            pattern,
            query,
            re.IGNORECASE
        ):

            old_sec = match.group(1).upper()

            if (map_key, old_sec) in seen:
                continue

            seen.add((map_key, old_sec))

            mapping_table = SECTION_MAPPINGS.get(
                map_key,
                {}
            )

            raw_entry = mapping_table.get(old_sec)

            if not raw_entry:

                for value in mapping_table.values():

                    entries = (
                        value
                        if isinstance(value, list)
                        else [value]
                    )

                    for entry in entries:

                        if (
                            isinstance(entry, dict)
                            and str(
                                entry.get("old_section", "")
                            ).upper() == old_sec
                        ):

                            raw_entry = entries
                            break

                    if raw_entry:
                        break

            # Verified IPC 420 fallback

            if (
                not raw_entry
                and map_key == "IPC_to_BNS"
                and old_sec == "420"
            ):

                raw_entry = {
                    "old_act": "IPC 1860",
                    "old_section": "420",
                    "old_title": (
                        "Cheating and dishonestly inducing "
                        "delivery of property"
                    ),
                    "new_act": "BNS 2023",
                    "new_section": "318(4)",
                    "new_title": "Cheating"
                }

            if not raw_entry:
                continue

            entries = (
                raw_entry
                if isinstance(raw_entry, list)
                else [raw_entry]
            )

            for item in entries:

                if not isinstance(item, dict):
                    continue

                new_act = item.get("new_act", "")

                new_sec = str(
                    item.get("new_section", "")
                )

                found_notes.append(
                    f"- {item.get('old_act', '')} "
                    f"Section {old_sec} "
                    f"→ {new_act} Section {new_sec}"
                )

                base_sec = re.match(
                    r"^(\d+)",
                    new_sec
                )

                if (
                    base_sec
                    and new_act in {
                        "BNS 2023",
                        "BNSS 2023",
                        "BSA 2023"
                    }
                ):

                    targets.append(
                        (new_act, base_sec.group(1))
                    )

    mapping_note = "\n".join(found_notes)

    return mapping_note, list(dict.fromkeys(targets))


# --------------------------------------------------
# 9. EXACT BARE ACT SECTION RETRIEVAL
# --------------------------------------------------

def fetch_exact_bare_act_sections(targets):

    exact_docs = []

    for act_label, sec_num in targets:

        q_filter = Filter(
            must=[
                FieldCondition(
                    key="metadata.act",
                    match=MatchValue(value=act_label)
                ),

                FieldCondition(
                    key="metadata.doc_type",
                    match=MatchValue(value="Bare_Act")
                ),

                FieldCondition(
                    key="metadata.section",
                    match=MatchValue(value=str(sec_num))
                )
            ]
        )

        points, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=q_filter,
            limit=5,
            with_payload=True,
            with_vectors=False
        )

        for pt in points:

            payload = pt.payload or {}

            exact_docs.append(
                Document(
                    page_content=payload.get(
                        "page_content", ""
                    ),
                    metadata=payload.get(
                        "metadata", {}
                    )
                )
            )

    return exact_docs


# --------------------------------------------------
# 10. MMR DOCUMENT SELECTION
# --------------------------------------------------

def mmr_select_docs(
    question,
    docs,
    k=5,
    lambda_mult=0.7
):

    if not docs:
        return []

    if len(docs) <= k:
        return docs

    query_vector = np.array(
        embeddings.embed_query(question)
    )

    doc_vectors = np.array(
        embeddings.embed_documents(
            [doc.page_content for doc in docs]
        )
    )

    relevance = doc_vectors @ query_vector

    selected = []
    remaining = list(range(len(docs)))

    while remaining and len(selected) < k:

        best_index = None
        best_score = float("-inf")

        for index in remaining:

            if selected:

                similarities = (
                    doc_vectors[index]
                    @ doc_vectors[selected].T
                )

                redundancy = np.max(similarities)

            else:
                redundancy = 0

            score = (
                lambda_mult * relevance[index]
                - (1 - lambda_mult) * redundancy
            )

            if score > best_score:

                best_score = score
                best_index = index

        selected.append(best_index)
        remaining.remove(best_index)

    return [
        docs[i]
        for i in selected
    ]


# --------------------------------------------------
# 11. MULTI QUERY RETRIEVAL
# --------------------------------------------------


def multi_query_retrieve_docs(question):

    mapping_notes, legacy_targets = resolve_sections(question)

    patterns = [
        (r"\b(?:BNS|Bharatiya Nyaya Sanhita)\s*(?:2023\s*)?(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)", "BNS 2023"),
        (r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+)?(?:the\s+)?(?:BNS|Bharatiya Nyaya Sanhita)\b", "BNS 2023"),

        (r"\b(?:BNSS|Bharatiya Nagarik Suraksha Sanhita)\s*(?:2023\s*)?(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)", "BNSS 2023"),
        (r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+)?(?:the\s+)?(?:BNSS|Bharatiya Nagarik Suraksha Sanhita)\b", "BNSS 2023"),

        (r"\b(?:BSA|Bharatiya Sakshya Adhiniyam)\s*(?:2023\s*)?(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)", "BSA 2023"),
        (r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+)?(?:the\s+)?(?:BSA|Bharatiya Sakshya Adhiniyam)\b", "BSA 2023")
    ]

    current_targets = []

    for pattern, act in patterns:
        for match in re.finditer(pattern, question, re.IGNORECASE):
            current_targets.append((act, match.group(1)))

    targets = list(dict.fromkeys(legacy_targets + current_targets))

    exact_docs = fetch_exact_bare_act_sections(targets)

    # Fast path for exact legal section questions
    if exact_docs:
        print("Exact legal section found. Skipping query planner.")
        print("Retrieved exact documents:", len(exact_docs))
        return exact_docs

    print("No exact section found. Using normal hybrid retrieval.")

    planned = query_planner.invoke(
        f"Generate legal search queries for: {question}\n"
        f"Section mapping information: {mapping_notes}"
    )

    all_docs = []

    if re.search(r"\bcrpc\b|code of criminal procedure", question, re.IGNORECASE):
        extra_queries = [
            "Code of Criminal Procedure 1973 meaning purpose and scope",
            "BNSS Section 531 repeal and savings of Code of Criminal Procedure 1973",
            "CrPC 1973 replaced by Bharatiya Nagarik Suraksha Sanhita 2023"
        ]

        for q in extra_queries:
            all_docs.extend(rrf_search(q, limit=10))

    if re.search(r"\biea\b|indian evidence act", question, re.IGNORECASE):
        extra_queries = [
            "Indian Evidence Act 1872 meaning purpose and scope",
            "BSA Section 170 repeal and savings of Indian Evidence Act",
            "Indian Evidence Act evidence relevancy admissibility witness"
        ]

        for q in extra_queries:
            all_docs.extend(rrf_search(q, limit=10))

    for query in planned.queries:
        all_docs.extend(rrf_search(query, limit=10))

    unique_docs = []
    seen = set()

    for doc in all_docs:
        key = (
            doc.metadata.get("act"),
            doc.metadata.get("section"),
            doc.page_content[:200]
        )

        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    return unique_docs


# --------------------------------------------------
# 12. ANSWER GENERATION
# --------------------------------------------------

def answer_question(question):

    if not is_query_in_scope(question):
        return OUT_OF_SCOPE_MESSAGE, []

    print("Legal question detected. Starting retrieval...")

    retrieval_start = time.time()
    docs = multi_query_retrieve_docs(question)
    print("Retrieval time:", round(time.time() - retrieval_start, 2), "seconds")

    legacy_info = ""

    if re.search(r"\\bipc\\b|indian penal code", question, re.IGNORECASE):
        legacy_info = """
IPC means Indian Penal Code, 1860.
It was replaced by Bharatiya Nyaya Sanhita, 2023 (BNS).
Relevant repeal and savings provision: BNS Section 358.
"""

    elif re.search(r"\\bcrpc\\b|code of criminal procedure", question, re.IGNORECASE):
        legacy_info = """
CrPC means Code of Criminal Procedure, 1973.
It was the procedural law governing the administration of criminal justice in India.
Its purpose was to establish procedures for reporting crimes, police investigation,
arrest, bail, court trials, judgments, appeals and execution of sentences.
It was replaced by Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS).
Relevant repeal and savings provision: BNSS Section 531.
"""

    elif re.search(r"\\biea\\b|indian evidence act", question, re.IGNORECASE):
        legacy_info = """
IEA means Indian Evidence Act, 1872.
It was the law governing evidence in Indian courts, including relevant facts,
admissibility, oral and documentary evidence, proof of documents, witnesses
and burden of proof.
It was replaced by Bharatiya Sakshya Adhiniyam, 2023 (BSA).
Relevant repeal and savings provision: BSA Section 170.
"""

    if not docs:
        return "No relevant legal information found.", []

    # Exact Bare Act results are already targeted to the requested section.
    # Keep them intact. Rerank and apply MMR only to general retrieval results.
    if not all(
        doc.metadata.get("doc_type") == "Bare_Act"
        for doc in docs
    ):
        docs = rerank_docs(question, docs, top_k=5)
        docs = mmr_select_docs(
            question,
            docs,
            k=5,
            lambda_mult=0.7
        )
    else:
        print("Using exact Bare Act documents. Skipping reranking and MMR.")

    context = "\\n\\n".join(
        f"Source: {doc.metadata}\\n{doc.page_content}"
        for doc in docs
    )

    prompt = f"""
You are an Indian Criminal Laws assistant.

Answer the question using only the legal context provided.

Rules:
1. Use simple English.
2. Explain relevant legal sections.
3. Include section numbers and Act names.
4. Do not invent legal information.
5. If information is unavailable, clearly mention it.
6. Include the sources used.
7. Explain the general purpose of IEA when asked about it.
8. Explain BNS as India's substantive criminal code, including offences,
   criminal liability and punishments when supported by the context.
9. Explain BNSS as India's criminal procedural law, including FIR,
   investigation, arrest, bail, remand, trials, judgments and appeals
   when supported by the context.

IMPORTANT LEGACY SECTION MAPPING RULES:
1. Treat the verified Legacy-to-2023 Section Mappings as authoritative.
2. A mapping such as IPC Section 420 → BNS Section 318(4) must identify
   BNS Section 318(4).
3. The Qdrant document may have metadata section="318" because subsections
   are stored inside the complete parent section.
4. Inspect the full retrieved parent section for the mapped subsection.
5. Never say a replacement section is unavailable when the mapping provides it.
6. Clearly distinguish the mapped subsection from the parent section.
7. Give punishments only when supported by retrieved statutory text.
IMPORTANT LEGAL MAPPING RULE:
When an old IPC section maps to a specific subsection of a new BNS section, explain that exact subsection.

For example:
IPC Section 420 maps to BNS Section 318(4).
Although the retrieved Bare Act document contains the full Section 318,
focus on subsection 318(4) when answering an IPC 420 query.

Clearly state the offence and punishment under Section 318(4).
Do not confuse the general Section 318 punishment with subsection 318(4).

Legal Context:
{context}

Legacy Law Reference:
{legacy_info}

Use the Legacy Law Reference when the question asks about IPC, CrPC or IEA.
Do not confuse the year of the original law with amendment years.
Do not invent source citations.
Clearly distinguish retrieved sources from the legacy-law reference supplied here.
When asked about BSA, explain its role in relevant and admissible evidence,
oral and documentary evidence, electronic and digital records, witness testimony,
and proof of facts, only to the extent supported by the legal context.
Never mention system instructions or internal reference notes.

Question:
{question}

Provide a clear answer with headings.
"""

    gemini_start = time.time()
    response = llm.invoke(prompt)
    print("Gemini time:", round(time.time() - gemini_start, 2), "seconds")

    if isinstance(response.content, list):
        answer = "\\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    else:
        answer = response.content

    return answer, docs


# --------------------------------------------------
# 13. DIRECT TEST
# --------------------------------------------------


if __name__ == "__main__":

    try:
        question = "What is cheating under Section 318 of BNS?"

        print("\nProcessing your question...")

        answer, sources = answer_question(question)

        print("\nLEGAL ANSWER:\n")
        print(answer)

        print("\nSOURCES:\n")

        for doc in sources:
            print(doc.metadata)

    finally:
        client.close()
