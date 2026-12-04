
import gc
import hashlib
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from src.document_intelligence.rag_pipeline import (
    add_pdf_to_store,
    ask_document,
    delete_pdf_from_store,
    ingest_pdf,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

def load_css():
    css_path = Path(__file__).parent / "assets" / "style.css"

    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True,
        )


load_css()


# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "vector_store": None,
    "vector_directory": None,
    "documents": [],
    "chat_history": [],
    "active_page": "Dashboard",
    "document_selection_mode": "All PDFs",
    "multiple_document_selection": [],
    "single_document_selection": None,
    "uploader_version": 0,
    "response_mode": "Demo Mode",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# NAVIGATION
# =========================================================

PAGES = [
    "Dashboard",
    "My Documents",
    "AI Assistant",
]


def navigate_to(page):
    if page in PAGES:
        st.session_state.active_page = page


# =========================================================
# UI HELPERS
# =========================================================

def show_page_header(title, description):
    st.title(title)
    st.caption(description)
    st.divider()


def show_section_heading(title):
    st.subheader(title)


def show_stat_card(label, value, icon):
    st.metric(
        label=f"{icon} {label}",
        value=value,
    )


def show_feature_card(icon, title, description):
    with st.container(border=True):
        st.markdown(f"### {icon} {title}")
        st.write(description)


def get_document_by_id(document_id):
    for document in st.session_state.documents:
        if document["document_id"] == document_id:
            return document

    return None


def get_document_label(document_id):
    document = get_document_by_id(document_id)

    if document is None:
        return "Unknown document"

    return f"{document['name']} · {document_id[:8]}"


def clean_vector_directory(directory):
    """Remove temporary Chroma storage."""

    if not directory:
        return

    path = Path(directory)

    if path.exists():
        gc.collect()
        shutil.rmtree(path, ignore_errors=True)


# =========================================================
# DOCUMENT PROCESSING
# =========================================================

def process_uploaded_files(uploaded_files):
    """
    Process multiple PDFs in one shared Chroma collection.

    The first PDF creates the vector store.
    Additional PDFs are added to the existing store.
    """

    if not uploaded_files:
        st.warning("Please select at least one PDF.")
        return

    successful = 0
    skipped = 0
    errors = []

    for uploaded_file in uploaded_files:

        original_name = Path(uploaded_file.name).name
        file_bytes = uploaded_file.getvalue()

        if not file_bytes:
            errors.append(f"{original_name}: File is empty.")
            continue

        document_id = hashlib.sha256(file_bytes).hexdigest()

        # Prevent duplicate uploads.
        if get_document_by_id(document_id):
            skipped += 1
            continue

        temporary_directory = None
        new_vector_directory = None
        created_new_store = False

        try:
            with st.spinner(f"Processing {original_name}..."):

                temporary_directory = tempfile.mkdtemp(
                    prefix="documind_pdf_"
                )

                pdf_path = Path(temporary_directory) / original_name
                pdf_path.write_bytes(file_bytes)

                # First PDF creates the shared vector store.
                if st.session_state.vector_store is None:

                    new_vector_directory = tempfile.mkdtemp(
                        prefix="documind_chroma_"
                    )

                    new_store = ingest_pdf(
                        file_path=pdf_path,
                        persist_directory=new_vector_directory,
                        document_id=document_id,
                    )

                    if new_store is None:
                        raise RuntimeError(
                            "PDF ingestion did not return a vector store."
                        )

                    st.session_state.vector_store = new_store
                    st.session_state.vector_directory = (
                        new_vector_directory
                    )

                    created_new_store = True

                else:

                    # Add another PDF to the existing collection.
                    add_pdf_to_store(
                        file_path=pdf_path,
                        vector_store=st.session_state.vector_store,
                        document_id=document_id,
                    )

                # Register only after successful ingestion.
                st.session_state.documents.append(
                    {
                        "document_id": document_id,
                        "name": original_name,
                        "size": len(file_bytes),
                    }
                )

                successful += 1

        except Exception as error:

            errors.append(f"{original_name}: {error}")

            if created_new_store:

                st.session_state.vector_store = None
                st.session_state.vector_directory = None

                clean_vector_directory(new_vector_directory)

            elif new_vector_directory:

                clean_vector_directory(new_vector_directory)

            elif st.session_state.vector_store is not None:

                # Roll back partially added chunks.
                try:
                    delete_pdf_from_store(
                        st.session_state.vector_store,
                        document_id,
                    )
                except Exception:
                    pass

        finally:

            if temporary_directory:
                shutil.rmtree(
                    temporary_directory,
                    ignore_errors=True,
                )

    if successful:
        st.session_state.chat_history = []

        st.success(
            f"Successfully processed {successful} PDF(s)."
        )

    if skipped:
        st.info(
            f"Skipped {skipped} duplicate PDF(s)."
        )

    for error in errors:
        st.error(error)


# =========================================================
# REMOVE ONE DOCUMENT
# =========================================================

def remove_document(document_id):
    """Remove one PDF without deleting other PDFs."""

    document = get_document_by_id(document_id)

    if document is None:
        st.warning("Document not found.")
        return

    try:
        vector_store = st.session_state.vector_store

        if vector_store is not None:
            delete_pdf_from_store(
                vector_store=vector_store,
                document_id=document_id,
            )

        st.session_state.documents = [
            item
            for item in st.session_state.documents
            if item["document_id"] != document_id
        ]

        # Remove deleted ID from multiple selection.
        st.session_state.multiple_document_selection = [
            selected_id
            for selected_id in st.session_state.multiple_document_selection
            if selected_id != document_id
        ]

        # Reset single selection if its document was deleted.
        remaining_ids = [
            item["document_id"]
            for item in st.session_state.documents
        ]

        if (
            st.session_state.get("single_document_selection")
            == document_id
        ):
            st.session_state.single_document_selection = (
                remaining_ids[0] if remaining_ids else None
            )

        st.session_state.chat_history = []

        if not st.session_state.documents:

            old_directory = st.session_state.vector_directory

            st.session_state.vector_store = None
            st.session_state.vector_directory = None

            st.session_state.multiple_document_selection = []
            st.session_state.single_document_selection = None

            del vector_store

            clean_vector_directory(old_directory)

        st.success(
            f"Removed {document['name']} successfully."
        )

    except Exception as error:
        st.error(f"Unable to remove document: {error}")


# =========================================================
# DOCUMENT SELECTION CALLBACKS
# =========================================================

def select_all_documents():
    """Select every currently uploaded PDF."""

    st.session_state.multiple_document_selection = [
        document["document_id"]
        for document in st.session_state.documents
    ]


def clear_document_selection():
    """Clear the multiple-PDF selection."""

    st.session_state.multiple_document_selection = []


# =========================================================
# DOCUMENT SELECTION
# =========================================================

def show_document_selection():
    """
    Let users search:
    1. Across all uploaded PDFs.
    2. Within one selected PDF.
    3. Within two or more selected PDFs.

    Always returns a list of document IDs.
    """

    documents = st.session_state.documents

    if not documents:
        return []

    document_ids = [
        document["document_id"]
        for document in documents
    ]

    valid_ids = set(document_ids)

    st.markdown("### 📚 Choose your documents")

    selection_mode = st.selectbox(
        "Where should DocuMind AI search?",
        options=[
            "All PDFs",
            "One PDF",
            "Multiple PDFs",
        ],
        key="document_selection_mode",
        help="Choose which uploaded documents should be used for your question.",
    )

    # -----------------------------------------------------
    # ALL PDFS
    # -----------------------------------------------------

    if selection_mode == "All PDFs":

        st.success(
            f"All {len(documents)} uploaded PDF(s) are selected."
        )

        with st.expander("View selected documents"):
            for document in documents:
                st.write(f"📄 {document['name']}")

        return document_ids

    # -----------------------------------------------------
    # ONE PDF
    # -----------------------------------------------------

    if selection_mode == "One PDF":

        current_single = st.session_state.get(
            "single_document_selection"
        )

        if current_single not in valid_ids:
            st.session_state.single_document_selection = (
                document_ids[0]
            )

        selected_id = st.selectbox(
            "Select one PDF",
            options=document_ids,
            format_func=get_document_label,
            key="single_document_selection",
        )

        if selected_id:
            selected_document = get_document_by_id(selected_id)

            if selected_document:
                st.success(
                    f"Searching only: {selected_document['name']}"
                )

            return [selected_id]

        return []

    # -----------------------------------------------------
    # MULTIPLE PDFS
    # -----------------------------------------------------

    if selection_mode == "Multiple PDFs":

        current_selection = st.session_state.get(
            "multiple_document_selection",
            [],
        )

        cleaned_selection = [
            selected_id
            for selected_id in current_selection
            if selected_id in valid_ids
        ]

        # Clean invalid selections before creating the widget.
        if cleaned_selection != current_selection:
            st.session_state.multiple_document_selection = (
                cleaned_selection
            )

        selected_ids = st.multiselect(
            "Select two or more PDFs",
            options=document_ids,
            format_func=get_document_label,
            key="multiple_document_selection",
            help="Choose at least two PDFs to search together.",
        )

        selected_count = len(selected_ids)

        if selected_count == 0:
            st.warning("Select at least two PDFs to continue.")

        elif selected_count == 1:
            st.warning(
                "Select one more PDF to use multiple-document search."
            )

        else:
            st.success(
                f"{selected_count} PDF(s) selected for searching."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.button(
                "Select all PDFs",
                use_container_width=True,
                key="select_all_multiple",
                on_click=select_all_documents,
            )

        with col2:
            st.button(
                "Clear selection",
                use_container_width=True,
                key="clear_multiple_selection",
                on_click=clear_document_selection,
            )

        if selected_count < 2:
            return []

        return selected_ids

    return []


# =========================================================
# QUESTION HANDLER
# =========================================================

def submit_question(
    question,
    selected_document_ids,
    response_mode,
):
    """
    Search only the selected PDFs.

    Demo Mode:
        Retrieves relevant PDF chunks without calling Groq.

    Live AI:
        Uses Groq to generate an answer from retrieved context.
    """

    if not question or not question.strip():
        return

    if st.session_state.vector_store is None:
        st.warning("Please process a PDF first.")
        return

    if not selected_document_ids:
        st.warning("Please select your PDF documents first.")
        return

    question = question.strip()

    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": question,
        }
    )

    try:

        if response_mode == "Demo Mode":
            spinner_message = (
                "Searching your PDFs and retrieving relevant excerpts..."
            )
        else:
            spinner_message = (
                "Searching your PDFs and generating an AI answer..."
            )

        with st.spinner(spinner_message):

            result = ask_document(
                vector_store=st.session_state.vector_store,
                question=question,
                document_ids=selected_document_ids,
                response_mode=response_mode,
            )

        if not isinstance(result, dict):
            raise RuntimeError(
                "Unexpected response from the RAG pipeline."
            )

        answer = result.get(
            "answer",
            "No answer was returned.",
        )

        sources = result.get("sources", [])

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": str(answer),
                "sources": sources,
                "response_mode": response_mode,
                "error": False,
            }
        )

    except Exception as error:

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": f"Unable to generate an answer: {error}",
                "sources": [],
                "response_mode": response_mode,
                "error": True,
            }
        )


# =========================================================
# CHAT EXPORT
# =========================================================

def export_chat_history():
    """Convert the current conversation into downloadable text."""

    lines = [
        "DOCUMIND AI - CONVERSATION HISTORY",
        "=" * 45,
        "",
    ]

    for message in st.session_state.chat_history:

        if message["role"] == "user":
            role = "YOU"
        else:
            role = "DOCUMIND AI"

        lines.append(f"{role}:")

        if message["role"] == "assistant":
            mode = message.get("response_mode", "Unknown")
            lines.append(f"Response mode: {mode}")

        lines.append(message["content"])
        lines.append("")

        sources = message.get("sources", [])

        if sources:

            lines.append("SOURCES:")

            for source in sources:

                filename = source.get(
                    "source",
                    "Unknown source",
                )

                page = source.get(
                    "page",
                    "Unknown page",
                )

                lines.append(
                    f"- {filename} | Page {page}"
                )

            lines.append("")

        lines.append("-" * 45)
        lines.append("")

    return "\n".join(lines)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ✦ DocuMind AI")
    st.caption("Intelligent Workspace")

    st.divider()

    st.caption("WORKSPACE")

    navigation_items = [
        ("Dashboard", "⌂"),
        ("My Documents", "▤"),
        ("AI Assistant", "✧"),
    ]

    for page, icon in navigation_items:

        is_active = (
            st.session_state.active_page == page
        )

        st.button(
            f"{icon}  {page}",
            key=f"nav_{page}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
            on_click=navigate_to,
            args=(page,),
        )

    st.divider()

    st.caption("WORKSPACE STATUS")

    document_count = len(
        st.session_state.documents
    )

    if document_count:

        st.success(
            f"{document_count} PDF(s) processed"
        )

        for document in st.session_state.documents:
            st.caption(f"📄 {document['name']}")

    else:

        st.info("No documents processed yet.")
        st.caption("Upload PDFs to get started.")

    st.divider()

    st.caption("✦ Your AI Workspace")
    st.caption("Understand documents. Find answers.")


# =========================================================
# CURRENT PAGE
# =========================================================

selected_page = st.session_state.active_page


# =========================================================
# DASHBOARD
# =========================================================

if selected_page == "Dashboard":

    show_page_header(
        "Welcome to DocuMind AI",
        "Your intelligent workspace for understanding multiple documents.",
    )

    document_count = len(
        st.session_state.documents
    )

    question_count = sum(
        1
        for message in st.session_state.chat_history
        if message["role"] == "user"
    )

    workspace_status = (
        "Ready"
        if st.session_state.vector_store is not None
        else "Waiting"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        show_stat_card(
            "Documents",
            document_count,
            "📄",
        )

    with col2:
        show_stat_card(
            "Questions asked",
            question_count,
            "💬",
        )

    with col3:
        show_stat_card(
            "AI Workspace",
            workspace_status,
            "✦",
        )

    show_section_heading("Get started")

    col1, col2 = st.columns(2)

    with col1:

        show_feature_card(
            "📂",
            "Build your document library",
            "Upload and process multiple PDFs in one searchable workspace.",
        )

        st.button(
            "Open My Documents →",
            use_container_width=True,
            on_click=navigate_to,
            args=("My Documents",),
            key="dashboard_documents_button",
        )

    with col2:

        show_feature_card(
            "✧",
            "Ask across your PDFs",
            "Find answers using relevant information from your documents.",
        )

        st.button(
            "Open AI Assistant →",
            use_container_width=True,
            on_click=navigate_to,
            args=("AI Assistant",),
            key="dashboard_assistant_button",
        )

    show_section_heading("Recent documents")

    if st.session_state.documents:

        for document in reversed(
            st.session_state.documents[-5:]
        ):

            with st.container(border=True):

                st.markdown(
                    f"📄 **{document['name']}**"
                )

                st.caption(
                    f"PDF · {document['size'] / 1024:.1f} KB · Processed"
                )

    else:

        st.info(
            "Your workspace is empty. "
            "Upload your first PDF to get started."
        )


# =========================================================
# MY DOCUMENTS
# =========================================================

elif selected_page == "My Documents":

    show_page_header(
        "My Documents",
        "Upload, organize and manage multiple PDF documents.",
    )

    show_section_heading("Add documents")

    # -----------------------------------------------------
    # DYNAMIC UPLOADER KEY
    # -----------------------------------------------------

    uploader_key = (
        f"document_uploader_{st.session_state.uploader_version}"
    )

    uploaded_files = st.file_uploader(
        "Drop your PDFs here or browse your computer",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF documents.",
        key=uploader_key,
    )

    if uploaded_files:

        st.info(
            f"{len(uploaded_files)} PDF(s) selected."
        )

        total_size = sum(
            len(file.getvalue())
            for file in uploaded_files
        )

        st.caption(
            f"Total size: {total_size / (1024 * 1024):.2f} MB"
        )

        if st.button(
            "✦ Process selected PDFs",
            type="primary",
            use_container_width=True,
            key="process_documents_button",
        ):

            process_uploaded_files(uploaded_files)

            # Create a fresh uploader after processing.
            st.session_state.uploader_version += 1

            # Reset the uploader without deleting processed PDFs.
            st.rerun()

    st.divider()

    show_section_heading("Your document library")

    if st.session_state.documents:

        st.caption(
            f"{len(st.session_state.documents)} document(s) available"
        )

        for document in list(
            st.session_state.documents
        ):

            with st.container(border=True):

                st.markdown(
                    f"### 📄 {document['name']}"
                )

                st.caption(
                    f"PDF · {document['size'] / 1024:.1f} KB"
                )

                st.success("Processed and searchable")

                col1, col2 = st.columns(2)

                with col1:

                    st.button(
                        "✧ Open AI Assistant",
                        type="primary",
                        use_container_width=True,
                        on_click=navigate_to,
                        args=("AI Assistant",),
                        key=f"open_{document['document_id']}",
                    )

                with col2:

                    confirmed = st.checkbox(
                        "Confirm removal",
                        key=f"confirm_{document['document_id']}",
                    )

                    if st.button(
                        "Remove",
                        use_container_width=True,
                        disabled=not confirmed,
                        key=f"remove_{document['document_id']}",
                    ):

                        remove_document(
                            document["document_id"]
                        )

                        st.rerun()

    else:

        st.info(
            "📂 Your library is empty. "
            "Upload your first PDF to start exploring."
        )


# =========================================================
# AI ASSISTANT
# =========================================================

elif selected_page == "AI Assistant":

    show_page_header(
        "AI Assistant",
        "Ask questions and explore information across your uploaded PDFs.",
    )

    if st.session_state.vector_store is None:

        st.warning(
            "You haven't processed any PDFs yet. "
            "Visit My Documents to upload and process files."
        )

        st.button(
            "Go to My Documents →",
            type="primary",
            on_click=navigate_to,
            args=("My Documents",),
            key="assistant_upload_button",
        )

    else:

        st.success(
            f"{len(st.session_state.documents)} PDF(s) available in your workspace."
        )

        # -------------------------------------------------
        # RESPONSE MODE SELECTOR
        # -------------------------------------------------

        st.markdown("### ✦ Choose response mode")

        response_mode = st.radio(
            "How should DocuMind AI respond?",
            options=[
                "Demo Mode",
                "Live AI",
            ],
            key="response_mode",
            horizontal=True,
            help=(
                "Demo Mode retrieves document excerpts without Groq. "
                "Live AI uses Groq to generate an AI answer."
            ),
        )

        if response_mode == "Demo Mode":

            st.info(
                "📖 Demo Mode is active. "
                "DocuMind AI will retrieve relevant PDF excerpts. "
                "No Groq API credits are used."
            )

        else:

            st.warning(
                "✦ Live AI is active. "
                "Submitting a question can use your Groq API credits."
            )

        # -------------------------------------------------
        # SELECT DOCUMENTS FOR SEARCH
        # -------------------------------------------------

        selected_document_ids = show_document_selection()

        st.divider()

        # -------------------------------------------------
        # CONVERSATION HEADER
        # -------------------------------------------------

        col1, col2, col3 = st.columns(
            [0.55, 0.225, 0.225]
        )

        with col1:
            show_section_heading("Conversation")

        with col2:

            if st.session_state.chat_history:

                st.download_button(
                    "⬇ Download Chat",
                    data=export_chat_history(),
                    file_name="documind_conversation.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="download_chat_button",
                )

        with col3:

            if st.session_state.chat_history:

                if st.button(
                    "Clear Chat",
                    use_container_width=True,
                    key="clear_chat_button",
                ):

                    st.session_state.chat_history = []
                    st.rerun()

        # -------------------------------------------------
        # EMPTY CHAT STATE
        # -------------------------------------------------

        if not st.session_state.chat_history:

            with st.container(border=True):

                st.markdown("### ✧ What would you like to know?")

                st.write(
                    "Choose your PDFs above, select a response mode, "
                    "then ask a question. DocuMind AI will search only "
                    "the selected documents."
                )

            st.write("")

            st.caption("Try one of these questions:")

            suggestions = [
                "Summarize the selected documents",
                "Explain the main concepts",
                "What are the important points?",
            ]

            suggestion_cols = st.columns(3)

            for index, suggestion in enumerate(suggestions):

                with suggestion_cols[index]:

                    if st.button(
                        suggestion,
                        use_container_width=True,
                        disabled=not selected_document_ids,
                        key=f"suggestion_{index}",
                    ):

                        submit_question(
                            suggestion,
                            selected_document_ids,
                            response_mode,
                        )

                        st.rerun()

        # -------------------------------------------------
        # DISPLAY CONVERSATION
        # -------------------------------------------------

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                if message.get("error"):
                    st.error(message["content"])

                else:
                    if message["role"] == "assistant":

                        message_mode = message.get(
                            "response_mode",
                            "Unknown",
                        )

                        st.caption(
                            f"Response mode: {message_mode}"
                        )

                    st.markdown(message["content"])

                sources = message.get("sources", [])

                if sources:

                    with st.expander("📚 View source references"):

                        seen_sources = set()

                        for source in sources:

                            filename = source.get(
                                "source",
                                "Unknown source",
                            )

                            page = source.get(
                                "page",
                                "Unknown page",
                            )

                            source_key = (
                                str(filename),
                                str(page),
                            )

                            if source_key not in seen_sources:

                                seen_sources.add(source_key)

                                st.markdown(
                                    f"📄 **{filename}** — Page {page}"
                                )

        # -------------------------------------------------
        # CHAT INPUT
        # -------------------------------------------------

        question = st.chat_input(
            "Ask a question about your selected PDFs...",
            disabled=not selected_document_ids,
        )

        if question:

            submit_question(
                question,
                selected_document_ids,
                response_mode,
            )

            st.rerun()