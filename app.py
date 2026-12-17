from __future__ import annotations

import streamlit as st  # type: ignore[import-not-found]

from promptsmith.config import get_settings
from promptsmith.generation import GenerationError, generate_answer, generate_prompt
import promptsmith.retrieval


st.set_page_config(page_title="PromptSmith", page_icon="✍️", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #182033;
        --muted: #687087;
        --line: #e7e9f1;
        --purple: #6d5ce8;
        --purple-dark: #5545ca;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 92% 2%, rgba(221, 216, 255, .45), transparent 28rem),
            #f7f8fc;
        color: var(--ink);
    }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.035em; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.4rem;
        margin: .25rem 0 1.5rem;
        color: white;
        border-radius: 24px;
        background: linear-gradient(118deg, #211d48 0%, #41349b 55%, #7667ed 100%);
        box-shadow: 0 18px 42px rgba(62, 49, 145, .18);
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 270px;
        height: 270px;
        right: -72px;
        top: -128px;
        border: 1px solid rgba(255,255,255,.2);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,.045), 0 0 0 58px rgba(255,255,255,.035);
    }
    .hero-kicker {
        display: inline-flex;
        gap: .45rem;
        align-items: center;
        padding: .35rem .7rem;
        color: #e5e0ff;
        border: 1px solid rgba(255,255,255,.2);
        border-radius: 999px;
        background: rgba(255,255,255,.09);
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    .hero h1 {
        position: relative;
        z-index: 1;
        margin: .9rem 0 .45rem;
        color: white;
        font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.08;
    }
    .hero p {
        position: relative;
        z-index: 1;
        max-width: 650px;
        margin: 0;
        color: #e4e1f8;
        font-size: 1.05rem;
        line-height: 1.65;
    }
    .feature-card {
        min-height: 96px;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: rgba(255,255,255,.86);
    }
    .feature-title { color: var(--ink); font-weight: 700; }
    .feature-copy { margin-top: .2rem; color: var(--muted); font-size: .85rem; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 18px;
        background: rgba(255,255,255,.92);
        box-shadow: 0 8px 26px rgba(30, 36, 62, .035);
    }
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input {
        border-color: #dfe2ec;
        border-radius: 12px;
        background: #fbfbfd;
    }
    [data-testid="stTextArea"] textarea:focus,
    [data-testid="stTextInput"] input:focus {
        border-color: var(--purple);
        box-shadow: 0 0 0 1px var(--purple);
    }
    div[role="radiogroup"] { gap: .75rem; }
    div[role="radiogroup"] label {
        padding: .55rem .8rem;
        border: 1px solid var(--line);
        border-radius: 10px;
        background: #fff;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] button {
        min-height: 2.85rem;
        border-radius: 11px;
        font-weight: 700;
    }
    [data-testid="stFormSubmitButton"] button[kind="primary"] {
        border: 0;
        background: linear-gradient(110deg, var(--purple), #806ef3);
        box-shadow: 0 6px 16px rgba(109, 92, 232, .2);
    }
    [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
        background: var(--purple-dark);
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--line);
        background: #fff;
    }
    .brand-mark {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: var(--ink);
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: -.03em;
    }
    .brand-icon {
        display: grid;
        width: 2.25rem;
        height: 2.25rem;
        place-items: center;
        border-radius: 10px;
        background: #eeeaff;
        font-size: 1.1rem;
    }
    .eyebrow {
        margin: 0 0 .3rem;
        color: var(--purple);
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 3rem; }
        .hero { padding: 1.5rem; border-radius: 18px; }
        .hero p { font-size: .95rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()

with st.sidebar:
    st.markdown(
        '<div class="brand-mark"><span class="brand-icon">✍️</span> PromptSmith</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown('<p class="eyebrow">Your workflow</p>', unsafe_allow_html=True)
    st.markdown(
        "Describe a task, choose how you want the AI to help, then review the "
        "guidance behind the result."
    )
    st.markdown("---")
    st.markdown("**Workspace settings**")
    st.caption(f"Generation · `{settings.generation_provider}`")
    st.caption(f"Model · `{settings.llm_model or 'not configured'}`")
    st.caption(f"Embeddings · `{settings.embedding_model}`")
    st.markdown("---")
    st.caption("Grounded answers. Reusable prompts. Sources you can inspect.")

st.markdown(
    """
    <section class="hero">
        <span class="hero-kicker">✦ Your AI writing workspace</span>
        <h1>Turn a rough idea into a great result.</h1>
        <p>Get a thoughtful answer or build a prompt you can use anywhere — grounded in practical guidance, not guesswork.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

feature_columns = st.columns(3)
features = [
    ("01 · Choose", "Writing or coding, tailored to your task"),
    ("02 · Generate", "Direct answers or copy-ready prompts"),
    ("03 · Understand", "Inspect the guidance behind every result"),
]
for column, (title, copy) in zip(feature_columns, features):
    with column:
        st.markdown(
            f'<div class="feature-card"><div class="feature-title">{title}</div>'
            f'<div class="feature-copy">{copy}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
st.markdown('<p class="eyebrow">Start with your task</p>', unsafe_allow_html=True)

with st.container(border=True):
    with st.form("prompt_form"):
        st.markdown("### What are we working on?")
        st.caption("A little context helps PromptSmith make the result more useful.")
        st.markdown("**Choose a workspace**")
        domain_choice = st.radio(
            "Choose a workspace",
            ["Writing", "Coding"],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.markdown("**What should PromptSmith create?**")
        output_mode = st.radio(
            "Choose your result",
            ["Direct answer", "Copy-ready prompt"],
            horizontal=True,
            label_visibility="collapsed",
        )
        task = st.text_area(
            "Describe your task",
            placeholder="Example: Help me draft a friendly update to a client about a delayed project.",
            height=135,
        )
        with st.expander("Add context and preferences (optional)"):
            context = st.text_area(
                "Useful context",
                placeholder="Audience, background, repository or framework details, source text, etc.",
                height=95,
            )
            preferences = st.text_input(
                "Preferences",
                placeholder="Tone, format, length, constraints, or how the code should be verified",
            )
        button_label = "Get direct answer" if output_mode == "Direct answer" else "Build my prompt"
        submitted = st.form_submit_button(button_label, type="primary", use_container_width=True)

if submitted:
    st.session_state["generated_result"] = None
    st.session_state["generation_error"] = None
    if not task.strip():
        st.warning("Describe the task first.")
    else:
        domain = domain_choice.lower()
        try:
            with st.spinner("Retrieving guidance and generating your result…"):
                sources, retrieval_ms = promptsmith.retrieval.retrieve(task, domain)
                generate = generate_answer if output_mode == "Direct answer" else generate_prompt
                result, model_name = generate(task, domain, context, preferences, sources)
            st.session_state["generated_result"] = result
            st.session_state["result_mode"] = output_mode
            st.session_state["retrieved_sources"] = sources
            st.session_state["retrieval_ms"] = retrieval_ms
            st.session_state["model_name"] = model_name
            st.session_state["generation_error"] = None
        except GenerationError as exc:
            st.session_state["generation_error"] = str(exc)
        except Exception as exc:
            st.session_state["generation_error"] = (
                f"Prompt generation could not complete ({type(exc).__name__}). "
                "Check that dependencies are installed and the embedding model is available."
            )

error = st.session_state.get("generation_error")
if error:
    st.error(error)
    if settings.generation_provider == "ollama" and "ollama" in error.lower():
        st.info("Start Ollama locally. If the selected model is missing, run `ollama pull` with its model name.")
    elif "LLM_API_KEY" in error:
        st.info("Add a valid API key to `LLM_API_KEY` in `.env`, then restart the app.")
    elif "LLM_" in error:
        st.info("Check `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in `.env`, then restart the app.")

if st.session_state.get("generated_result"):
    result = st.session_state["generated_result"]
    result_mode = st.session_state.get("result_mode", "Direct answer")
    st.write("")
    st.markdown('<p class="eyebrow">Your result</p>', unsafe_allow_html=True)
    with st.container(border=True):
        heading_column, action_column = st.columns([3, 1])
        with heading_column:
            st.markdown("### Your answer" if result_mode == "Direct answer" else "### Your copy-ready prompt")
            st.caption(
                f"Created with {st.session_state['model_name']} · "
                f"guidance retrieved in {st.session_state['retrieval_ms']:.1f} ms"
            )
        with action_column:
            file_name = "promptsmith-answer.txt" if result_mode == "Direct answer" else "promptsmith-prompt.txt"
            st.download_button(
                "Download result",
                data=result,
                file_name=file_name,
                mime="text/plain",
                use_container_width=True,
            )
        if result_mode == "Direct answer":
            st.markdown(result)
        else:
            st.code(result, language=None)

    sources = st.session_state.get("retrieved_sources", [])
    with st.expander(f"Explore the {len(sources)} guidance passages used", expanded=False):
        if not sources:
            st.info("No guidance passages were retrieved for this task.")
        for index, source in enumerate(sources, start=1):
            with st.container(border=True):
                st.markdown(f"**{index:02d} · {source['title']}**")
                st.caption(f"{source['category']} · {source['source']}")
                st.write(source["text"])
                st.caption(f"Relevance score · {source['similarity']:.3f}")
                st.progress(max(0.0, min(1.0, source["similarity"])))
