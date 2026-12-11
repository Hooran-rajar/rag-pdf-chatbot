import os
import io
import hashlib
from typing import List, Dict, Any

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -----------------------------
# App configuration
# -----------------------------
st.set_page_config(
    page_title="Chat with your PDF | RAG",
    page_icon="📚",
    layout="wide",
)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4


# -----------------------------
# Cached resources
# -----------------------------
@st.cache_resource(show_spinner="Loading the open-source embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once per running app instance."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


# -----------------------------
# PDF processing
# -----------------------------
def extract_pdf_pages(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text page by page so retrieved chunks can cite page numbers."""
    reader = PdfReader(io.BytesIO(pdf_bytes))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError(
                "This PDF is password-protected. Upload an unlocked PDF."
            ) from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_text = " ".join(page_text.split())
        if page_text:
            pages.append({"page": page_number, "text": page_text})

    if not pages:
        raise ValueError(
            "No selectable text was found. This may be a scanned/image-only PDF. "
            "OCR support is not included in this starter version."
        )

    return pages


def split_into_chunks(
    pages: List[Dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Split each page into overlapping character chunks."""
    chunks = []

    for page_item in pages:
        text = page_item["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_item["page"],
                })

            if end >= len(text):
                break

            start = max(0, end - overlap)

    return chunks


# -----------------------------
# Embeddings and FAISS
# -----------------------------
def build_faiss_index(
    chunks: List[Dict[str, Any]],
    model: SentenceTransformer,
):
    """Create normalized vectors and an inner-product FAISS index."""
    texts = [item["text"] for item in chunks]

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index


def retrieve_chunks(
    question: str,
    index,
    chunks: List[Dict[str, Any]],
    model: SentenceTransformer,
    top_k: int = TOP_K,
) -> List[Dict[str, Any]]:
    """Embed the question and retrieve the most similar PDF chunks."""
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)

    number_to_fetch = min(top_k, len(chunks))
    scores, indices = index.search(query_vector, number_to_fetch)

    results = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index == -1:
            continue

        item = dict(chunks[int(chunk_index)])
        item["score"] = float(score)
        results.append(item)

    return results


# -----------------------------
# Groq answer generation
# -----------------------------
def get_groq_api_key():
    """Read the key from Streamlit secrets or the local environment."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""

    return secret_key or os.getenv("GROQ_API_KEY", "")


def generate_answer(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
) -> str:
    """Ask Groq to answer using only the retrieved PDF context."""
    client = Groq(api_key=api_key)

    context_parts = []
    for number, item in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Source {number} | PDF page {item['page']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = (
        "You are a careful PDF question-answering assistant. "
        "Answer the user's question using only the supplied PDF context. "
        "Do not invent facts or use outside knowledge to fill gaps. "
        "If the answer is not present in the context, clearly say that "
        "the uploaded document does not provide enough information. "
        "When making a factual claim, cite its source page like [Page 3]. "
        "If multiple pages support the answer, cite all relevant pages. "
        "Use clear, direct language."
    )

    user_prompt = (
        f"PDF CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer from the PDF context and include page citations."
    )

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_completion_tokens=1200,
    )

    answer = completion.choices[0].message.content
    return answer or "The model returned an empty response."


# -----------------------------
# Session state helpers
# -----------------------------
def initialize_session_state():
    defaults = {
        "processed_file_hash": None,
        "chunks": [],
        "faiss_index": None,
        "document_name": None,
        "messages": [],
        "processing_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# -----------------------------
# User interface
# -----------------------------
st.title("📚 Chat with your PDF")
st.caption(
    "A Retrieval-Augmented Generation (RAG) demo using open-source embeddings, "
    "FAISS vector search, and Groq for answer generation."
)

with st.sidebar:
    st.header("⚙️ Settings")
    groq_model = st.text_input(
        "Groq model ID",
        value=DEFAULT_GROQ_MODEL,
        help="Use a model ID currently available in your Groq account.",
    )
    top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=8, value=TOP_K)
    st.divider()
    st.markdown("**Pipeline**")
    st.write("1. Extract PDF text")
    st.write("2. Split text into chunks")
    st.write("3. Tokenize and create embeddings")
    st.write("4. Store vectors in FAISS")
    st.write("5. Retrieve relevant chunks")
    st.write("6. Generate an answer with Groq")

api_key = get_groq_api_key()
if not api_key:
    st.warning(
        "Groq API key not found. Add GROQ_API_KEY to your local environment "
        "or Streamlit Cloud Secrets before asking questions."
    )

uploaded_pdf = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"],
    help="Upload a text-based PDF. Scanned PDFs need OCR, which is not included here.",
)

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.processed_file_hash != file_hash:
        st.session_state.processed_file_hash = None
        st.session_state.chunks = []
        st.session_state.faiss_index = None
        st.session_state.messages = []
        st.session_state.document_name = uploaded_pdf.name

        try:
            with st.status("Processing your PDF...", expanded=True) as status:
                st.write("Step 1/4 — Extracting text from PDF pages...")
                pages = extract_pdf_pages(pdf_bytes)

                st.write("Step 2/4 — Splitting extracted text into overlapping chunks...")
                chunks = split_into_chunks(pages)

                if not chunks:
                    raise ValueError("The PDF did not produce any usable text chunks.")

                st.write("Step 3/4 — Loading the open-source embedding model...")
                embedding_model = load_embedding_model()

                st.write("Step 4/4 — Creating embeddings and storing them in FAISS...")
                vector_index = build_faiss_index(chunks, embedding_model)

                st.session_state.chunks = chunks
                st.session_state.faiss_index = vector_index
                st.session_state.processed_file_hash = file_hash
                st.session_state.document_name = uploaded_pdf.name

                status.update(
                    label="PDF processed successfully!",
                    state="complete",
                    expanded=False,
                )

            st.success(
                f"Indexed **{len(chunks)} chunks** from **{len(pages)} text pages**."
            )
        except Exception as exc:
            st.session_state.processing_error = str(exc)
            st.error(f"PDF processing failed: {exc}")

    if st.session_state.faiss_index is not None:
        st.success(f"Ready to chat with: **{st.session_state.document_name}**")
        st.caption(
            f"Vector database: FAISS (in-memory) · "
            f"Embedding model: {EMBEDDING_MODEL_NAME}"
        )

        with st.expander("Preview retrieved document chunks"):
            preview_count = min(3, len(st.session_state.chunks))
            for i, item in enumerate(st.session_state.chunks[:preview_count], start=1):
                st.markdown(f"**Chunk {i} — Page {item['page']}**")
                st.write(item["text"][:700] + ("..." if len(item["text"]) > 700 else ""))

        # Display conversation history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("Retrieved PDF sources"):
                        for source in message["sources"]:
                            st.markdown(
                                f"**Page {source['page']}** · "
                                f"Similarity score: `{source['score']:.3f}`"
                            )
                            st.write(source["text"])

        question = st.chat_input("Ask a question about your PDF...")
        if question:
            st.session_state.messages.append(
                {"role": "user", "content": question}
            )
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                if not api_key:
                    st.error("Add your Groq API key before asking a question.")
                else:
                    try:
                        with st.spinner("Finding relevant passages and generating an answer..."):
                            embedding_model = load_embedding_model()
                            retrieved = retrieve_chunks(
                                question=question,
                                index=st.session_state.faiss_index,
                                chunks=st.session_state.chunks,
                                model=embedding_model,
                                top_k=top_k,
                            )
                            answer = generate_answer(
                                question=question,
                                retrieved_chunks=retrieved,
                                api_key=api_key,
                                model_name=groq_model.strip(),
                            )

                        st.markdown(answer)
                        with st.expander("Retrieved PDF sources"):
                            for source in retrieved:
                                st.markdown(
                                    f"**Page {source['page']}** · "
                                    f"Similarity score: `{source['score']:.3f}`"
                                )
                                st.write(source["text"])

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": retrieved,
                        })
                    except Exception as exc:
                        error_message = (
                            "I couldn't complete the answer. Check your Groq key, "
                            "model ID, internet connection, and Groq usage limits. "
                            f"Technical detail: {exc}"
                        )
                        st.error(error_message)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_message,
                        })
else:
    st.info("Upload a PDF to start the RAG pipeline.")
    st.markdown(
        """
        **What happens after upload?**

        - The PDF text is extracted page by page.
        - Text is divided into overlapping chunks.
        - The embedding model tokenizes each chunk internally and converts it
          into a numerical vector.
        - FAISS stores those vectors and searches for chunks related to your question.
        - Groq receives the question plus the retrieved passages and generates an answer.
        """
    )

if st.button("Clear document and chat", use_container_width=False):
    for key in [
        "processed_file_hash",
        "chunks",
        "faiss_index",
        "document_name",
        "messages",
        "processing_error",
    ]:
        st.session_state[key] = None if key in {
            "processed_file_hash", "faiss_index", "document_name", "processing_error"
        } else []
    st.rerun()
