from __future__ import annotations

import os
from typing import Dict, List
from urllib.parse import quote

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000").rstrip("/")
PDF_ICON = "\U0001F4C4"
CACHE_ICON = "\u26A1"
STARTER_PROMPTS = [
    "Summarize this PDF",
    "What are the key points?",
    "List all topics covered",
    "Explain the main conclusions",
]

st.set_page_config(page_title="Chat with your PDFs", page_icon=PDF_ICON, layout="wide")


def api_request(method: str, path: str, **kwargs) -> Dict:
    url = f"{BACKEND_URL}{path}"
    timeout = kwargs.pop("timeout", 300)
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        detail = exc.response.text
        try:
            detail = exc.response.json().get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(str(detail)) from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Backend request failed: {exc}") from exc


def fetch_documents() -> List[str]:
    return api_request("GET", "/documents").get("documents", [])


def upload_documents(files) -> Dict:
    payload = [
        ("files", (uploaded_file.name, uploaded_file.getvalue(), "application/pdf"))
        for uploaded_file in files
    ]
    return api_request("POST", "/upload", files=payload, timeout=600)


def delete_document(filename: str) -> Dict:
    return api_request("DELETE", f"/document/{quote(filename, safe='')}")


def query_documents(question: str, filenames: List[str]) -> Dict:
    return api_request(
        "POST",
        "/query",
        json={"question": question, "filenames": filenames},
        timeout=300,
    )


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

st.title(f"{PDF_ICON} Chat with your PDFs")

documents_error = None
try:
    documents = fetch_documents()
except RuntimeError as exc:
    documents = []
    documents_error = str(exc)

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button(
        "Upload",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        try:
            with st.spinner("Uploading PDFs..."):
                result = upload_documents(uploaded_files)
            st.success(
                f"Uploaded {len(result['uploaded'])} file(s) and stored {result['total_chunks']} chunks."
            )
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Uploaded Documents")

    if documents_error:
        st.error(documents_error)

    selected_documents: List[str] = []
    if not documents:
        st.caption("No PDFs uploaded yet.")
    else:
        for document in documents:
            columns = st.columns([4, 2])
            is_selected = columns[0].checkbox(
                document,
                value=st.session_state.get(f"select_{document}", True),
                key=f"select_{document}",
            )
            if is_selected:
                selected_documents.append(document)

            if columns[1].button(
                "Delete",
                key=f"delete_{document}",
                use_container_width=True,
            ):
                try:
                    with st.spinner(f"Deleting {document}..."):
                        delete_document(document)
                    st.session_state.pop(f"select_{document}", None)
                    st.success(f"Deleted {document}.")
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))

    st.session_state.selected_documents = selected_documents
    st.caption(f"Selected documents: {len(selected_documents)}")

starter_columns = st.columns(2)
for index, prompt in enumerate(STARTER_PROMPTS):
    if starter_columns[index % 2].button(prompt, use_container_width=True):
        st.session_state.pending_prompt = prompt

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(str(message["content"]))
        else:
            st.markdown(str(message["content"]))
            if message.get("cached"):
                st.caption(f"{CACHE_ICON} Cached response")
            source_chunks = list(message.get("source_chunks", []))
            if source_chunks:
                with st.expander("Source Chunks"):
                    for index, chunk in enumerate(source_chunks, start=1):
                        st.markdown(f"**Chunk {index}**")
                        st.write(chunk)

prompt = st.chat_input("Ask a question about the selected PDFs")
if prompt is None and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
elif prompt is not None:
    st.session_state.pending_prompt = None

if prompt:
    if not st.session_state.selected_documents:
        st.warning("Select at least one uploaded PDF from the sidebar before asking a question.")
    else:
        user_message = {"role": "user", "content": prompt}
        st.session_state.messages.append(user_message)
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching the selected PDFs..."):
                    result = query_documents(prompt, st.session_state.selected_documents)
                st.markdown(result["answer"])
                if result.get("cached"):
                    st.caption(f"{CACHE_ICON} Cached response")
                if result.get("source_chunks"):
                    with st.expander("Source Chunks"):
                        for index, chunk in enumerate(result["source_chunks"], start=1):
                            st.markdown(f"**Chunk {index}**")
                            st.write(chunk)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "cached": result.get("cached", False),
                    "source_chunks": result.get("source_chunks", []),
                }
            )
        except RuntimeError as exc:
            st.error(str(exc))
