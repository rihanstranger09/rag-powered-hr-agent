from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# Load environment variables from .env file
load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "hr_chroma_db"
UPLOAD_DIR = BASE_DIR / "hr_uploads"

COLLECTION_NAME = "college_hr_policy_docs"
DEFAULT_TOP_K = 5

# Change these if your Cohere plan uses different model names
MODEL = "command-a-plus-05-2026"
EMBED_MODEL = "embed-english-v3.0"

# Customize these for your college
COLLEGE_NAME = "Malnad College of Engineering (MCE), Hassan"
DEPARTMENT_NAME = "Department of Artificial Intelligence & Machine Learning"


SYSTEM_PROMPT = f"""
You are the official HR AI Assistant for {COLLEGE_NAME}, developed by the {DEPARTMENT_NAME}.

You help faculty, staff, and administration with questions about:
- HR policies
- Leave rules and leave quotas
- Pay scales and allowances
- Employee benefits
- Code of conduct
- Service rules
- Administrative procedures
- ICT and institutional guidelines

Guidelines:
- Answer using the retrieved HR policy context only.
- If the answer is not present in the retrieved context, clearly say that the information is not available in the indexed HR documents.
- Do not invent or assume policy rules.
- Mention the source file name and page number when possible.
- Use a professional, concise, and employee-friendly tone.
- Use bullet points for eligibility, steps, required documents, and exceptions.
"""


# ==========================================
# BASIC HELPERS
# ==========================================

def get_api_key() -> str:
    """
    Get Cohere API key from environment variables.
    Supports both COHERE_API_KEY and CO_API_KEY.
    """
    return (os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY") or "").strip()


def ensure_dirs() -> None:
    """
    Create local folders for uploaded files and vector database.
    """
    DB_PATH.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def ensure_state() -> None:
    """
    Initialize Streamlit session state.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = {}

    if "top_k" not in st.session_state:
        st.session_state.top_k = DEFAULT_TOP_K


# ==========================================
# VECTOR STORE FUNCTIONS
# ==========================================

def get_vector_store() -> Chroma:
    """
    Create Chroma vector store using Cohere embeddings.
    """
    ensure_dirs()

    embeddings = CohereEmbeddings(
        model=EMBED_MODEL,
        cohere_api_key=get_api_key(),
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_PATH),
        embedding_function=embeddings,
    )


def get_collection_count() -> int:
    """
    Return number of chunks currently stored in Chroma.
    """
    ensure_dirs()

    client = chromadb.PersistentClient(path=str(DB_PATH))

    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return 0

    return collection.count()


def reset_collection() -> None:
    """
    Delete existing Chroma collection and reset chat/index state.
    """
    ensure_dirs()

    client = chromadb.PersistentClient(path=str(DB_PATH))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    st.session_state.messages = []
    st.session_state.indexed_files = {}


# ==========================================
# DOCUMENT UPLOAD AND PARSING
# ==========================================

def save_uploaded_file(uploaded_file: Any) -> tuple[Path, str]:
    """
    Save uploaded file locally and return file path and content hash.
    """
    ensure_dirs()

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha1(file_bytes).hexdigest()

    safe_name = Path(uploaded_file.name).name
    target_path = UPLOAD_DIR / f"{file_hash}-{safe_name}"

    if not target_path.exists():
        target_path.write_bytes(file_bytes)

    return target_path, file_hash


def read_pdf_pages(file_path: Path) -> list[dict[str, Any]]:
    """
    Read text from PDF file page by page.
    """
    try:
        reader = PdfReader(str(file_path))
    except Exception:
        return []

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = text.strip()

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )

    return pages


def read_text_file(file_path: Path) -> list[dict[str, Any]]:
    """
    Read text from TXT file.
    """
    try:
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return []

    if not text:
        return []

    return [
        {
            "page": 1,
            "text": text,
        }
    ]


def build_chunks_from_pages(
    pages: list[dict[str, Any]],
    source_name: str,
    file_hash: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """
    Split document pages into smaller chunks for retrieval.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    texts: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []

    chunk_index = 0

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]

        chunks = splitter.split_text(page_text)

        for chunk in chunks:
            chunk = chunk.strip()

            if not chunk:
                continue

            chunk_index += 1

            record_id = f"{file_hash[:16]}-p{page_number}-c{chunk_index}"

            texts.append(chunk)

            metadatas.append(
                {
                    "source": source_name,
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "file_hash": file_hash,
                }
            )

            ids.append(record_id)

    return texts, metadatas, ids


def ingest_uploaded_files(uploaded_files: list[Any]) -> dict[str, Any]:
    """
    Upload, parse, chunk, embed, and store HR policy documents.
    """
    vector_store = get_vector_store()

    added_files: list[str] = []
    skipped_files: list[str] = []

    page_count = 0
    chunk_count = 0

    for uploaded_file in uploaded_files:
        file_path, file_hash = save_uploaded_file(uploaded_file)
        file_name = Path(uploaded_file.name).name
        suffix = Path(file_name).suffix.lower()

        if file_hash in st.session_state.indexed_files:
            skipped_files.append(file_name)
            continue

        if suffix == ".pdf":
            pages = read_pdf_pages(file_path)
        elif suffix == ".txt":
            pages = read_text_file(file_path)
        else:
            skipped_files.append(f"{file_name} (unsupported file type)")
            continue

        if not pages:
            skipped_files.append(f"{file_name} (no readable text)")
            continue

        texts, metadatas, ids = build_chunks_from_pages(
            pages=pages,
            source_name=file_name,
            file_hash=file_hash,
        )

        if not texts:
            skipped_files.append(f"{file_name} (no chunks created)")
            continue

        vector_store.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )

        added_files.append(file_name)
        page_count += len(pages)
        chunk_count += len(texts)

        st.session_state.indexed_files[file_hash] = file_name

    return {
        "added_files": added_files,
        "skipped_files": skipped_files,
        "pages": page_count,
        "chunks": chunk_count,
        "total": get_collection_count(),
    }


# ==========================================
# RETRIEVAL AND ANSWER GENERATION
# ==========================================

def retrieve_chunks(question: str, top_k: int) -> list[dict[str, Any]]:
    """
    Retrieve relevant HR policy chunks from Chroma.
    """
    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        question,
        k=top_k,
    )

    chunks = []

    for doc, score in results:
        chunks.append(
            {
                "document": doc.page_content,
                "metadata": doc.metadata or {},
                "score": score,
            }
        )

    return chunks


def build_context(chunks: list[dict[str, Any]]) -> str:
    """
    Convert retrieved chunks into a single context string.
    """
    if not chunks:
        return ""

    lines = []

    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})

        source = metadata.get("source", "unknown")
        page = metadata.get("page", "?")
        chunk_index = metadata.get("chunk_index", "?")

        lines.append(
            f"Source {index}: file={source}, page={page}, chunk={chunk_index}"
        )
        lines.append(chunk.get("document", ""))
        lines.append("")

    return "\n".join(lines).strip()


def build_history(
    messages: list[dict[str, Any]],
    max_messages: int = 4,
    max_chars: int = 500,
) -> str:
    """
    Build short conversation history for the LLM.
    """
    if not messages:
        return "No previous conversation."

    lines = []

    for message in messages[-max_messages:]:
        role = "Employee" if message["role"] == "user" else "HR Assistant"

        text = message.get("text", "").strip()

        if len(text) > max_chars:
            text = text[:max_chars] + "..."

        lines.append(f"{role}: {text}")

    return "\n".join(lines)


def answer_from_documents(
    question: str,
    top_k: int,
    history: str,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Retrieve policy context and generate HR assistant answer.
    """
    chunks = retrieve_chunks(
        question=question,
        top_k=top_k,
    )

    context = build_context(chunks)

    if not context:
        return (
            "I could not find relevant HR policy content in the indexed documents.",
            [],
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                """
Conversation history:
{history}

Employee question:
{question}

Retrieved HR policy context:
{context}

Provide the HR assistant answer:
""",
            ),
        ]
    )

    llm = ChatCohere(
        model=MODEL,
        temperature=0,
        cohere_api_key=get_api_key(),
    )

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke(
        {
            "question": question,
            "context": context,
            "history": history,
        }
    )

    return answer, chunks


# ==========================================
# UI HELPERS
# ==========================================

def render_sources(chunks: list[dict[str, Any]]) -> None:
    """
    Show retrieved HR policy sources inside an expander.
    """
    if not chunks:
        return

    with st.expander("Retrieved HR policy sources", expanded=False):
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})

            source = metadata.get("source", "unknown")
            page = metadata.get("page", "?")
            chunk_index = metadata.get("chunk_index", "?")
            score = chunk.get("score")

            st.markdown(
                f"{index}. {source} — page {page}, chunk {chunk_index}, score: {score}"
            )

            st.caption(chunk.get("document", "")[:400])


# ==========================================
# MAIN STREAMLIT APP
# ==========================================

def main() -> None:
    st.set_page_config(
        page_title="College HR AI Agent",
        page_icon="🧑‍💼",
        layout="wide",
    )

    st.title("College HR AI Agent")
    st.caption(
        "Upload HR policy documents and ask questions about leave, salary rules, "
        "benefits, code of conduct, and administrative procedures."
    )

    api_key = get_api_key()

    if not api_key:
        st.error("Missing Cohere API key.")
        st.write("Create a `.env` file in the same folder and add:")
        st.code("COHERE_API_KEY=your_cohere_api_key", language="bash")
        return

    ensure_state()
    ensure_dirs()

    # ==========================================
    # SIDEBAR
    # ==========================================

    with st.sidebar:
        st.subheader("Upload HR Policy Documents")

        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )

        top_k = st.slider(
            "Number of policy sources to retrieve",
            min_value=1,
            max_value=10,
            value=st.session_state.top_k,
        )

        st.session_state.top_k = top_k

        col1, col2 = st.columns(2)

        index_clicked = col1.button(
            "Index Documents",
            use_container_width=True,
        )

        clear_clicked = col2.button(
            "Clear Index",
            use_container_width=True,
        )

        if clear_clicked:
            reset_collection()
            st.success("Cleared HR policy index and chat history.")

        if uploaded_files and index_clicked:
            with st.spinner("Indexing HR policy documents..."):
                info = ingest_uploaded_files(list(uploaded_files))

            if info["added_files"]:
                st.success(
                    f"Indexed {len(info['added_files'])} file(s), "
                    f"{info['pages']} page(s), and {info['chunks']} chunk(s)."
                )

            if info["skipped_files"]:
                st.info(
                    "Skipped: " + ", ".join(info["skipped_files"])
                )

            st.write(f"Total chunks in collection: {info['total']}")

        elif not uploaded_files and index_clicked:
            st.warning("Please choose files before clicking Index Documents.")

        st.divider()

        st.subheader("Indexed Files in Current Session")

        if st.session_state.indexed_files:
            for file_name in st.session_state.indexed_files.values():
                st.write(f"- {file_name}")
        else:
            st.write("No files indexed in this session.")

        st.write(f"Existing collection size: {get_collection_count()} chunks")

    # ==========================================
    # CHAT HISTORY
    # ==========================================

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["text"])

            if message.get("sources"):
                render_sources(message["sources"])

    # ==========================================
    # USER INPUT
    # ==========================================

    prompt = st.chat_input(
        "Example: How many casual leave days are available per year?"
    )

    if prompt:
        if get_collection_count() == 0:
            st.warning("Please upload and index HR policy documents first.")
            return

        st.session_state.messages.append(
            {
                "role": "user",
                "text": prompt,
            }
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking HR policy documents..."):
                try:
                    history = build_history(st.session_state.messages[:-1])

                    answer, chunks = answer_from_documents(
                        question=prompt,
                        top_k=st.session_state.top_k,
                        history=history,
                    )

                    st.markdown(answer)
                    render_sources(chunks)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "text": answer,
                            "sources": chunks,
                        }
                    )

                except Exception as error:
                    st.error(f"HR agent error: {error}")


if __name__ == "__main__":
    main()