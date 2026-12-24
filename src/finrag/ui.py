"""The web interface: a chat on the left, the passages behind each answer on the right."""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import gradio as gr

from finrag.engine import BLOCKED, Engine, Turn
from finrag.llm import LLMError
from finrag.schema import Answer, Hit

TITLE = "Financial Reports RAG"
ANSWER_MODE = "Answer"
SEARCH_MODE = "Search only (no LLM)"
MAX_UPLOAD_MB = 50

EXAMPLES = [
    "What was Alphabet's total revenue in 2023?",
    "What were NVIDIA's total audit fees in fiscal 2023?",
    "Compare R&D spending at Microsoft and Alphabet",
    "What was Apple's revenue in 2023?",
    "Who chairs Alphabet's board?",
]

ABSTAINED_TEXT = (
    "I could not find this in the indexed reports. "
    "The closest passages are listed under Sources so you can check."
)
NO_PASSAGES = "<p class='hint'>Passages used for the latest question appear here.</p>"

# Only system fonts and local assets: the page must not call out to third parties.
THEME = gr.themes.Base(
    primary_hue="blue",
    neutral_hue="slate",
    font=["system-ui", "sans-serif"],
    font_mono=["ui-monospace", "monospace"],
)
CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
#sources { max-height: 760px; overflow-y: auto; }
.passage { border: 1px solid var(--border-color-primary); border-radius: 8px;
           padding: 10px 12px; margin-bottom: 10px; }
.passage.cited { border-left: 4px solid var(--color-accent); }
.passage header { display: flex; justify-content: space-between; gap: 8px; font-weight: 600; }
.passage header span:last-child { font-weight: 400; white-space: nowrap; }
.passage .text { white-space: pre-wrap; overflow-wrap: anywhere; margin-top: 6px;
                 font-size: var(--text-sm); }
.hint { color: var(--body-text-color-subdued); }
"""

_MARKUP = re.compile(r"[\\`*_{}\[\]()#+\-.!|~$:>]")
logger = logging.getLogger(__name__)
Messages = list[dict[str, str]]


def _plain(text: str) -> str:
    """Show text literally in the chat.

    Model output is influenced by PDF text, so it must not be able to create links, images
    (which would make the browser call a remote server) or HTML.
    """
    return _MARKUP.sub(lambda m: f"&#{ord(m.group())};", html.escape(text, quote=False))


def _sources_html(hits: Sequence[Hit], cited: Sequence[int] | None = None) -> str:
    """Render passages; ``cited`` is None when no answer was generated."""
    if not hits:
        return NO_PASSAGES
    cards = []
    for number, hit in enumerate(hits, start=1):
        used = cited is not None and number in cited
        status = "" if cited is None else ("Cited" if used else "Not cited")
        cards.append(
            f"<article class='passage{' cited' if used else ''}'>"
            f"<header><span>[{number}] {html.escape(hit.chunk.title)}, "
            f"page {hit.chunk.page}</span><span>{status}</span></header>"
            f"<div class='text'>{html.escape(hit.chunk.text)}</div></article>"
        )
    return "".join(cards)


def _format_answer(answer: Answer) -> str:
    if answer.abstained:
        return ABSTAINED_TEXT
    text = _plain(answer.text)
    if answer.warnings:
        notes = "\n".join(f"- {_plain(warning)}" for warning in answer.warnings)
        text += f"\n\n**Check this answer:**\n{notes}"
    return text


def _llm_help(error: LLMError) -> str:
    return (
        f"**The language model is not available.** {_plain(str(error))}\n\n"
        "Start an OpenAI-compatible server, or set `FINRAG_LLM_BASE_URL`, `FINRAG_LLM_MODEL` "
        "and `FINRAG_LLM_API_KEY` (see `.env.example`), then restart. "
        f"Retrieved passages are listed under Sources, and *{SEARCH_MODE}* works without a model."
    )


def _respond(
    engine: Engine, question: str, mode: str, chat: Messages, history: list[Turn]
) -> Iterator[tuple[Messages, str, list[Turn], str]]:
    """Yield (chat, sources, history, question box) as each pipeline stage finishes."""
    question = question.strip()
    if not question:
        yield chat, gr.skip(), history, ""
        return
    chat = [*chat, {"role": "user", "content": _plain(question)}]

    def show(reply: str, sources: str) -> tuple[Messages, str, list[Turn], str]:
        return [*chat, {"role": "assistant", "content": reply}], sources, history, ""

    yield show("Searching the reports...", NO_PASSAGES)

    if mode == SEARCH_MODE:
        hits = engine.search(question)
        yield show(
            f"Found {len(hits)} passages. They are listed under Sources.", _sources_html(hits)
        )
        return

    # The three stages are called separately so passages survive a failed generation.
    failure: LLMError | None = None
    standalone = question
    try:
        if not engine.allows(question):
            yield show(BLOCKED, NO_PASSAGES)
            return
        standalone = engine.standalone_question(question, history)
    except LLMError as error:
        failure = error
    hits = engine.search(standalone)
    if failure is None:
        yield show("Writing the answer...", _sources_html(hits))
        try:
            answer = engine.answer(standalone, hits)
        except LLMError as error:
            failure = error
    if failure is not None:
        yield show(_llm_help(failure), _sources_html(hits))
        return

    # Only real answers become context for follow-up questions.
    if not answer.abstained:
        history = [*history, (question, answer.text)]
    yield show(_format_answer(answer), _sources_html(answer.hits, answer.cited))


def _add_report(engine: Engine, path: str) -> tuple[Engine | None, str]:
    """Return an engine that also searches the PDF (None on failure) and a status message."""
    pdf = Path(path)
    name = _plain(pdf.name)
    if pdf.suffix.lower() != ".pdf":
        return None, "Only PDF files can be added."
    if pdf.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
        return None, f"{name} is larger than {MAX_UPLOAD_MB} MB."
    try:
        extended = engine.with_reports([pdf])
    except ValueError as error:
        return None, _plain(str(error))
    except Exception:  # pypdf raises many types for damaged or encrypted files
        logger.exception("Could not read an uploaded PDF")
        return None, f"Could not read {name}. It may be damaged or password protected."
    passages = sum(chunk.source == pdf.name for chunk in extended.index.chunks)
    return extended, f"Added {name} ({passages} passages). Only this browser session can see it."


def build_app(engine: Engine) -> gr.Blocks:
    def ask(
        question: str,
        mode: str,
        chat: Messages,
        history: list[Turn],
        session: Engine | None,
    ) -> Iterator[tuple[Messages, str, list[Turn], str]]:
        yield from _respond(session or engine, question, mode, chat, history)

    def upload(path: str | None, session: Engine | None) -> tuple[Engine | None, Any, None]:
        if path is None:
            return session, gr.skip(), None
        extended, message = _add_report(session or engine, path)
        # The file box is cleared so that another report can be added.
        return extended or session, message, None

    reports = ", ".join(sorted(_plain(title) for title in engine.index.titles.values()))
    app = gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(3600, 3600))
    with app:
        # gr.State deep-copies its initial value, so None stands for the shared engine.
        session = gr.State(None)
        history = gr.State([])
        gr.Markdown(f"# {TITLE}\nCited answers from: {reports}.")
        with gr.Row():
            with gr.Column(scale=3, min_width=360):
                chat = gr.Chatbot(
                    label="Conversation",
                    height=460,
                    buttons=["copy"],
                    feedback_options=None,
                    latex_delimiters=[],
                    allow_tags=False,
                )
                question = gr.Textbox(
                    label="Question",
                    placeholder="Ask about revenue, costs, risks or governance",
                    submit_btn="Ask",
                )
                mode = gr.Radio([ANSWER_MODE, SEARCH_MODE], value=ANSWER_MODE, label="Mode")
                gr.Examples(EXAMPLES, inputs=question, label="Example questions")
                clear = gr.Button("Clear conversation", size="sm")
                with gr.Accordion("Add your own report (PDF)", open=False):
                    pdf = gr.File(
                        label=f"PDF with a text layer, up to {MAX_UPLOAD_MB} MB",
                        file_types=[".pdf"],
                    )
                    status = gr.Markdown()
            with gr.Column(scale=2, min_width=320):
                gr.Markdown("### Sources")
                sources = gr.HTML(NO_PASSAGES, elem_id="sources")

        question.submit(
            ask,
            [question, mode, chat, history, session],
            [chat, sources, history, question],
            api_name="ask",
        )
        pdf.upload(upload, [pdf, session], [session, status, pdf], api_name="upload")
        clear.click(lambda: ([], [], NO_PASSAGES), None, [chat, history, sources])
    return app


def launch(engine: Engine, host: str, port: int) -> None:
    build_app(engine).queue().launch(
        server_name=host,
        server_port=port,
        share=False,
        theme=THEME,
        css=CSS,
        max_file_size=f"{MAX_UPLOAD_MB}mb",
        footer_links=[],
    )
