import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import docx2txt
import streamlit as st
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredFileLoader,
)
from langchain_community.document_loaders.parsers.images import RapidOCRBlobParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import RateLimitError
from pypdf import PdfReader
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit.typing import UploadedFile


APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploads"
PROVIDERS = {
    "Groq": ("GROQ_API_KEY", "openai/gpt-oss-20b"),
    "Gemini": ("GOOGLE_API_KEY", "gemini-1.5-flash"),
    "OpenAI": ("OPENAI_API_KEY", "gpt-4o"),
}
FEATURES = [
    "AI tutor",
    "Ask your notes",
    "Practice & flashcards",
    "Translator",
]
TRANSLATION_LANGUAGES = [
    "English",
    "Hindi",
    "Telugu",
    "Tamil",
    "Kannada",
    "Malayalam",
    "Bengali",
    "Gujarati",
    "Marathi",
    "Punjabi",
    "Urdu",
    "Spanish",
    "French",
    "German",
    "Italian",
    "Portuguese",
    "Chinese (Simplified)",
    "Japanese",
    "Korean",
    "Arabic",
    "Russian",
    "Turkish",
    "Dutch",
    "Polish",
    "Indonesian",
    "Vietnamese",
    "Greek",
    "Thai",
    "Swahili",
    "Ukrainian",
]


class AIProviderError(RuntimeError):
    pass


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_api_key(key_name: str) -> str | None:
    key = os.environ.get(key_name)
    if key:
        return key

    try:
        key = st.secrets.get(key_name)
    except StreamlitSecretNotFoundError:
        key = None
    if key:
        return str(key)

    # Keep existing local config.json setups working while users migrate to secrets.
    config_path = APP_DIR / "config.json"
    if config_path.is_file():
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
        key = config.get(key_name)
        if key:
            return str(key)
    return None


def is_provider_configured(provider: str) -> bool:
    key_name, _ = PROVIDERS[provider]
    return bool(get_api_key(key_name))


def generate_text(
    provider: str,
    system_prompt: str,
    prompt: str,
    temperature: float = 0.3,
    history: list[dict[str, str]] | None = None,
) -> str:
    key_name, model_name = PROVIDERS[provider]
    api_key = get_api_key(key_name)
    if not api_key:
        raise ValueError(
            f"No {provider} API key is configured. Add {key_name} to "
            "Streamlit secrets or an environment variable."
        )

    history = history or []
    if provider == "Groq":
        model = ChatGroq(model=model_name, temperature=temperature, api_key=api_key)
        messages = [SystemMessage(content=system_prompt)]
        for message in history:
            message_type = HumanMessage if message["role"] == "user" else AIMessage
            messages.append(message_type(content=message["content"]))
        messages.append(HumanMessage(content=prompt))
        response = model.invoke(messages).content
    elif provider == "OpenAI":
        model = ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)
        messages = [SystemMessage(content=system_prompt)]
        for message in history:
            message_type = HumanMessage if message["role"] == "user" else AIMessage
            messages.append(message_type(content=message["content"]))
        messages.append(HumanMessage(content=prompt))
        response = model.invoke(messages).content
    else:
        import httpx
        from google import genai
        from google.genai import errors, types

        contents = [
            types.Content(
                role="user" if message["role"] == "user" else "model",
                parts=[types.Part.from_text(text=message["content"])],
            )
            for message in history
        ]
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        )
        try:
            with genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=45_000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            ) as client:
                result = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt
                    ),
                )
        except errors.APIError as error:
            raise AIProviderError(f"Gemini API error: {error}") from error
        except httpx.TimeoutException as error:
            raise AIProviderError(
                "Gemini took too long to respond. Please try again."
            ) from error
        except httpx.RequestError as error:
            raise AIProviderError(
                "Could not connect to Gemini. Check your internet connection and try again."
            ) from error
        response = result.text
        if not response:
            raise AIProviderError(
                "Gemini returned no text. Try rephrasing your question."
            )

    if isinstance(response, str):
        return response.strip()
    if isinstance(response, list):
        return "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in response
        ).strip()
    return str(response).strip()


def load_document_text(path: Path):
    extension = path.suffix.lower()
    if extension == ".pdf":
        documents = PyPDFLoader(str(path)).load()
        if not any(document.page_content.strip() for document in documents):
            documents = PyPDFLoader(
                str(path),
                extract_images=True,
                images_parser=RapidOCRBlobParser(),
            ).load()
    elif extension == ".docx":
        documents = Docx2txtLoader(str(path)).load()
    elif extension == ".csv":
        documents = CSVLoader(str(path)).load()
    elif extension == ".doc":
        documents = UnstructuredFileLoader(str(path)).load()
    else:
        documents = TextLoader(str(path), encoding="utf-8").load()

    if not documents or not any(document.page_content.strip() for document in documents):
        raise ValueError("No readable text was found in the document.")
    return documents


def build_rag_chain(file_path: Path, file_hash: str):
    documents = load_document_text(file_path)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
    ).split_documents(documents)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=load_embeddings(),
        persist_directory=str(APP_DIR / "chroma_db"),
        collection_name=f"doc_{file_hash[:20]}",
    )
    api_key = get_api_key("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "No Groq API key is configured. Add GROQ_API_KEY to "
            "Streamlit secrets or an environment variable."
        )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )
    return ConversationalRetrievalChain.from_llm(
        llm=ChatGroq(
            model=PROVIDERS["Groq"][1],
            temperature=0,
            api_key=api_key,
        ),
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
    )


def extract_uploaded_text(uploaded_file: UploadedFile) -> str:
    extension = Path(uploaded_file.name).suffix.lower()
    content = uploaded_file.getvalue()
    if extension == ".pdf":
        return "\n\n".join(
            page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages
        ).strip()
    if extension in {".txt", ".md", ".csv"}:
        if extension == ".csv":
            rows = csv.reader(io.StringIO(content.decode("utf-8-sig")))
            return "\n".join(", ".join(row) for row in rows).strip()
        return content.decode("utf-8-sig").strip()
    if extension == ".docx":
        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)
        try:
            return docx2txt.process(str(temp_path)).strip()
        finally:
            temp_path.unlink(missing_ok=True)
    raise ValueError("Choose a PDF, DOCX, TXT, Markdown, or CSV lesson file.")


def parse_study_set(response: str, mode: str) -> list[dict[str, object]]:
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError("The model returned an unreadable study set. Please try again.") from error

    expected_key = "questions" if mode == "Quiz" else "cards"
    items = payload.get(expected_key) if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("The model returned an empty or invalid study set. Please try again.")

    for item in items:
        if not isinstance(item, dict):
            raise ValueError("The model returned an invalid study item. Please try again.")
        if mode == "Quiz":
            options = item.get("options")
            if (
                not isinstance(item.get("question"), str)
                or not isinstance(options, list)
                or len(options) < 2
                or not all(isinstance(option, str) for option in options)
                or item.get("answer") not in options
                or not isinstance(item.get("explanation"), str)
            ):
                raise ValueError("The model returned an invalid quiz question. Please try again.")
        elif not all(
            isinstance(item.get(field), str) and item[field].strip()
            for field in ("term", "definition")
        ):
            raise ValueError("The model returned an invalid flashcard. Please try again.")
    return items


def render_tutor(provider: str):
    st.title("Your AI tutor", icon=":material/school:")
    st.caption("Ask a question, work through a tricky idea, or get a clear explanation.")

    messages = st.session_state.tutor_messages
    suggestion = None
    if not messages:
        with st.container(border=True):
            st.markdown("**Not sure where to start?**")
            st.caption("Ask for a simple explanation, a worked example, or a study plan.")
            suggestion = st.pills(
                "Try a prompt",
                [
                    "Explain a hard topic simply",
                    "Help me make a study plan",
                    "Give me a practice question",
                ],
                disabled=not is_provider_configured(provider),
                key="tutor_suggestions",
            )

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Ask your tutor anything...",
        disabled=not is_provider_configured(provider),
        key="tutor_input",
    )
    if suggestion:
        prompt = suggestion
    if prompt:
        history = messages.copy()
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner(f"Thinking with {provider}..."):
                    reply = generate_text(
                        provider,
                        "You are a thoughtful study tutor. Teach clearly and accurately, "
                        "use examples when helpful, and guide the student instead of "
                        "doing their learning for them. Keep answers well structured.",
                        prompt,
                        temperature=0.4,
                        history=history,
                    )
            except AIProviderError as error:
                st.error(str(error), title="Gemini couldn't respond")
            else:
                st.markdown(reply)
                messages.append({"role": "user", "content": prompt})
                messages.append({"role": "assistant", "content": reply})


def render_document_qa():
    st.title("Ask your notes", icon=":material/menu_book:")
    st.caption("Upload class notes and ask questions grounded in what you shared.")
    uploaded_file = st.file_uploader(
        "Choose a lesson document",
        type=["pdf", "txt", "docx", "doc", "csv", "md"],
        key="rag_uploader",
    )

    if uploaded_file:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        file_state_key = f"{uploaded_file.name}:{file_hash}"
        if st.session_state.rag_file_state != file_state_key:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            file_path = UPLOAD_DIR / f"{file_hash}{Path(uploaded_file.name).suffix.lower()}"
            file_path.write_bytes(file_bytes)
            st.session_state.rag_file_name = uploaded_file.name
            st.session_state.rag_file_path = file_path
            st.session_state.rag_file_hash = file_hash
            st.session_state.rag_file_state = file_state_key
            st.session_state.rag_chain = None
            st.session_state.rag_messages = []

        if st.button(
            "Index this document",
            icon=":material/auto_awesome:",
            disabled=not is_provider_configured("Groq"),
            key="build_rag_index",
        ):
            with st.spinner("Reading and indexing your notes..."):
                st.session_state.rag_chain = build_rag_chain(
                    st.session_state.rag_file_path,
                    st.session_state.rag_file_hash,
                )
            st.success("Your notes are ready. Ask a question below.")

    if not is_provider_configured("Groq"):
        st.info("Add a Groq API key to enable document answers.")

    for message in st.session_state.rag_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.markdown(source)

    question = st.chat_input(
        "Ask a question about your notes...",
        disabled=st.session_state.rag_chain is None,
        key="rag_chat_input",
    )
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your notes..."):
                result = st.session_state.rag_chain.invoke({"question": question})
                answer = result["answer"]
                st.markdown(answer)
                sources = []
                source_documents = result.get("source_documents", [])
                if source_documents:
                    with st.expander("Sources"):
                        for index, document in enumerate(source_documents, start=1):
                            source_name = Path(
                                document.metadata.get(
                                    "source",
                                    st.session_state.rag_file_name,
                                )
                            ).name
                            page = document.metadata.get("page")
                            location = f", page {page + 1}" if isinstance(page, int) else ""
                            snippet = " ".join(document.page_content.split())
                            if len(snippet) > 280:
                                snippet = snippet[:277] + "..."
                            source = f"**{source_name}{location}**\n\n{snippet}"
                            st.markdown(source)
                            sources.append(source)
        st.session_state.rag_messages.append({"role": "user", "content": question})
        st.session_state.rag_messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


def render_study_studio(provider: str):
    st.title("Practice & flashcards", icon=":material/style:")
    st.caption("Turn a lesson into quick revision cards or a self-checking quiz.")
    with st.form("study_set_form"):
        lesson_text = st.text_area(
            "Paste your lesson or notes",
            height=180,
            placeholder="Paste the key ideas, definitions, or class notes here...",
        )
        lesson_file = st.file_uploader(
            "Or add a lesson file",
            type=["pdf", "docx", "txt", "md", "csv"],
            key="study_file",
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            mode = st.selectbox("Study activity", ["Quiz", "Flashcards"])
        with col2:
            difficulty = st.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"])
        with col3:
            item_count = st.selectbox("Number of items", [5, 8, 10], index=0)
        submitted = st.form_submit_button(
            "Create study set",
            icon=":material/auto_awesome:",
            width="stretch",
            disabled=not is_provider_configured(provider),
        )

    if submitted:
        source_parts = [lesson_text.strip()] if lesson_text.strip() else []
        if lesson_file is not None:
            uploaded_text = extract_uploaded_text(lesson_file)
            if uploaded_text:
                source_parts.append(uploaded_text)
        source = "\n\n".join(source_parts)
        if not source:
            st.error("Paste some lesson content or upload a lesson file first.")
        else:
            if mode == "Quiz":
                format_instructions = (
                    'Return only valid JSON in this shape: {"questions": [{"question": '
                    '"...", "options": ["...", "...", "...", "..."], "answer": '
                    '"one exact option", "explanation": "..."}]}.'
                )
            else:
                format_instructions = (
                    'Return only valid JSON in this shape: {"cards": '
                    '[{"term": "...", "definition": "..."}]}.'
                )
            prompt = (
                f"Create {item_count} {difficulty.lower()} {mode.lower()} from this lesson. "
                "Use only facts supported by the lesson. Avoid duplicate items. "
                f"{format_instructions}\n\nLESSON:\n{source}"
            )
            try:
                with st.spinner("Building your study set..."):
                    response = generate_text(
                        provider,
                        "You create accurate, student-friendly study materials. "
                        "Follow the requested output format exactly.",
                        prompt,
                        temperature=0.2,
                    )
                    items = parse_study_set(response, mode)
            except AIProviderError as error:
                st.error(str(error), title="Gemini couldn't create the study set")
            else:
                previous_set = st.session_state.study_set
                if previous_set and previous_set["mode"] == "Quiz":
                    for index in range(1, len(previous_set["items"]) + 1):
                        st.session_state.pop(f"quiz_answer_{index}", None)
                st.session_state.study_set = {
                    "mode": mode,
                    "items": items,
                    "source_name": lesson_file.name if lesson_file else "Pasted lesson",
                }
                st.session_state.quiz_checked = False

    study_set = st.session_state.study_set
    if study_set:
        st.subheader(f"{study_set['mode']} from {study_set['source_name']}")
        items = study_set["items"]
        if study_set["mode"] == "Flashcards":
            for index, card in enumerate(items, start=1):
                with st.expander(f"{index}. {card['term']}"):
                    st.write(card["definition"])
        else:
            for index, question in enumerate(items, start=1):
                st.markdown(f"**{index}. {question['question']}**")
                st.radio(
                    f"Choose an answer for question {index}",
                    question["options"],
                    index=None,
                    key=f"quiz_answer_{index}",
                    label_visibility="collapsed",
                )
            if st.button("Check my answers", icon=":material/check_circle:"):
                st.session_state.quiz_checked = True
            if st.session_state.quiz_checked:
                score = sum(
                    st.session_state.get(f"quiz_answer_{index}") == question["answer"]
                    for index, question in enumerate(items, start=1)
                )
                st.metric("Your score", f"{score} / {len(items)}")
                for index, question in enumerate(items, start=1):
                    selected = st.session_state.get(f"quiz_answer_{index}")
                    if selected == question["answer"]:
                        st.success(f"Question {index}: correct")
                    else:
                        st.info(f"Question {index}: answer — {question['answer']}")
                    st.caption(question["explanation"])


def render_translator(provider: str):
    st.title("Translator", icon=":material/translate:")
    st.caption(f"Translate your study notes into 30 languages with {provider}.")
    if not is_provider_configured(provider):
        key_name = PROVIDERS[provider][0]
        st.info(f"Add a {provider} API key ({key_name}) to enable translation.")

    with st.form("translation_form"):
        input_text = st.text_area(
            "Enter text to translate",
            height=180,
            placeholder="Paste your study notes here...",
            key="translation_input",
        )
        col1, col2 = st.columns(2)
        with col1:
            source_language = st.selectbox(
                "From",
                TRANSLATION_LANGUAGES,
                index=0,
                key="translation_source",
            )
        with col2:
            target_language = st.selectbox(
                "To",
                TRANSLATION_LANGUAGES,
                index=2,
                key="translation_target_language",
            )
        submitted = st.form_submit_button(
            "Translate",
            icon=":material/translate:",
            width="stretch",
            disabled=not is_provider_configured(provider),
            key="translate_submit",
        )

    if submitted:
        if not input_text.strip():
            st.error("Enter some text to translate.")
        else:
            st.session_state.translation_result = None
            try:
                with st.spinner(f"Translating to {target_language}..."):
                    result = generate_text(
                        provider,
                        "You are a professional translator. Translate the user's text "
                        f"from {source_language} to {target_language}. "
                        "Return only the translated text, nothing else.",
                        input_text,
                        temperature=0,
                    )
            except RateLimitError as error:
                if (
                    getattr(error, "code", None) == "insufficient_quota"
                    or "no credits remaining" in str(error).lower()
                ):
                    st.error(
                        "Your OpenAI API account has no credits remaining. Add credits, "
                        "then retry the translation.",
                        title="OpenAI API credits exhausted",
                    )
                    st.link_button(
                        "Open OpenAI billing settings",
                        "https://platform.openai.com/settings/organization/billing/",
                    )
                else:
                    st.error(
                        f"{provider}'s rate limit was reached. Wait briefly, then retry.",
                        title=f"{provider} rate limit reached",
                    )
            except AIProviderError as error:
                st.error(str(error), title=f"{provider} couldn't translate")
            else:
                st.session_state.translation_result = result
                st.session_state.translation_target = target_language
                st.session_state.translation_original_length = len(input_text)

    if st.session_state.translation_result:
        result = st.session_state.translation_result
        translated_language = st.session_state.translation_target
        st.subheader(f"Translation ({translated_language})")
        st.success(result)
        st.download_button(
            "Download translation",
            result,
            f"translation_{translated_language}.txt",
            icon=":material/download:",
        )
        col1, col2 = st.columns(2)
        col1.metric(
            "Original length",
            f"{st.session_state.translation_original_length} chars",
        )
        col2.metric("Translated length", f"{len(result)} chars")


st.set_page_config(
    page_title="Study Buddy",
    page_icon=":material/school:",
    layout="wide",
)

st.session_state.setdefault("navigation", FEATURES[0])
st.session_state.setdefault("tutor_messages", [])
st.session_state.setdefault("rag_file_state", None)
st.session_state.setdefault("rag_file_name", None)
st.session_state.setdefault("rag_file_path", None)
st.session_state.setdefault("rag_file_hash", None)
st.session_state.setdefault("rag_chain", None)
st.session_state.setdefault("rag_messages", [])
st.session_state.setdefault("study_set", None)
st.session_state.setdefault("quiz_checked", False)
st.session_state.setdefault("translation_result", None)
st.session_state.setdefault("translation_target", None)
st.session_state.setdefault("translation_original_length", 0)

with st.sidebar:
    st.title("Study Buddy", icon=":material/school:")
    st.caption("A calmer, clearer way to study.")
    page = st.radio(
        "Your study tools",
        FEATURES,
        key="navigation",
        label_visibility="visible",
    )
    st.selectbox("AI model", list(PROVIDERS), key="selected_provider")
    st.caption("The selected model is used across all study tools.")
    if not is_provider_configured(st.session_state.selected_provider):
        st.warning(
            f"Add a {PROVIDERS[st.session_state.selected_provider][0]} key "
            "to enable AI responses.",
            icon=":material/key:",
        )

provider = st.session_state.selected_provider
if page == "AI tutor":
    render_tutor(provider)
elif page == "Ask your notes":
    render_document_qa()
elif page == "Practice & flashcards":
    render_study_studio(provider)
else:
    render_translator(provider)
