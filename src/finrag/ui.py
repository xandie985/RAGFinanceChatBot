"""The web interface: a centred chat, with the passages behind each answer beside it."""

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
# Pixel drawings and styles ship with the package.
ASSETS = Path(__file__).parent / "assets"
CSS = (ASSETS / "ui.css").read_text(encoding="utf-8")
HEADLINE = (ASSETS / "headline.svg").read_text(encoding="utf-8")
LOGO = (ASSETS / "logo.svg").read_text(encoding="utf-8")

# A figure with at least two digits, such as 307,394 or 85.5. Years are left out.
_FIGURE = re.compile(r"((?<![\d.,])(?!(?:19|20)\d\d(?![\d,.]*\d))\d[\d,.]*\d(?!\d))")

_MARKUP = re.compile(r"[\\`*_{}\[\]()#+\-.!|~$:>]")
logger = logging.getLogger(__name__)
Messages = list[dict[str, str]]


def _plain(text: str) -> str:
    """Show text literally in the chat.

    Model output is influenced by PDF text, so it must not be able to create links, images
    (which would make the browser call a remote server) or HTML.
    """
    return _MARKUP.sub(lambda m: f"&#{ord(m.group())};", html.escape(text, quote=False))


def _marked(text: str, figures: set[str]) -> str:
    """Escape ``text`` and highlight the figures the answer quotes."""
    parts = _FIGURE.split(text)  # the figures are at the odd positions
    return "".join(
        f"<mark>{html.escape(part)}</mark>" if i % 2 and part in figures else html.escape(part)
        for i, part in enumerate(parts)
    )


def _sources_html(hits: Sequence[Hit], cited: Sequence[int] | None = None, answer: str = "") -> str:
    """Render passages; ``cited`` is None when no answer was generated."""
    if not hits:
        return NO_PASSAGES
    figures = set(_FIGURE.findall(answer))
    summary = f"{len(hits)} passages"
    if cited is not None:
        summary += f", {len(cited)} cited"
    cards = [f"<p class='hint'>{summary}</p>"]
    for number, hit in enumerate(hits, start=1):
        used = cited is not None and number in cited
        status = "" if cited is None else ("Cited" if used else "Not cited")
        # Cited passages start open, so the evidence is visible without a click.
        opened = " open" if used or not cited else ""
        cards.append(
            f"<details class='passage{' cited' if used else ''}'{opened}>"
            f"<summary><b>{number}</b><span>{html.escape(hit.chunk.title)}, "
            f"page {hit.chunk.page}</span><em>{status}</em></summary>"
            f"<div class='text'>{_marked(hit.chunk.text, figures if used else set())}</div>"
            "</details>"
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
    yield show(_format_answer(answer), _sources_html(answer.hits, answer.cited, answer.text))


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
    ) -> Iterator[tuple[Any, ...]]:
        for step in _respond(session or engine, question, mode, chat, history):
            # The greeting makes way for the conversation and its sources.
            messages, sources, turns, box = step
            started = bool(messages)
            yield (
                gr.update(value=messages, visible=started),
                sources,
                turns,
                box,
                gr.update(visible=not started),
                gr.update(visible=started),
                gr.update(visible=not started),
            )

    def reset() -> tuple[Any, ...]:
        shown, hidden = gr.update(visible=True), gr.update(visible=False)
        empty = gr.update(value=[], visible=False)
        return empty, NO_PASSAGES, [], "", shown, hidden, shown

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
        with gr.Row(elem_id="bar", equal_height=True):
            gr.HTML(f"<div class='brand'>{LOGO}<strong>{TITLE}</strong></div>")
            clear = gr.Button("New chat", elem_id="new-chat", scale=0, min_width=120)
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=3, min_width=360, elem_id="conversation"):
                with gr.Column(elem_id="welcome") as welcome:
                    gr.HTML(
                        f"<div class='welcome'>{HEADLINE}"
                        f"<p>Cited answers from: {reports}.</p></div>"
                    )
                chat = gr.Chatbot(
                    show_label=False,
                    elem_id="chat",
                    height=None,
                    min_height=200,
                    max_height="62vh",
                    buttons=["copy"],
                    feedback_options=None,
                    latex_delimiters=[],
                    allow_tags=False,
                    visible=False,
                )
                with gr.Column(elem_id="composer"):
                    question = gr.Textbox(
                        show_label=False,
                        container=False,
                        placeholder="Ask about revenue, risks or costs",
                        submit_btn="Ask",
                        elem_id="question",
                    )
                    mode = gr.Radio(
                        [ANSWER_MODE, SEARCH_MODE],
                        value=ANSWER_MODE,
                        show_label=False,
                        container=False,
                        elem_id="mode",
                    )
                with gr.Row(elem_id="suggestions") as suggestions:
                    cards = [
                        gr.Button(example, elem_classes="card", min_width=160)
                        for example in EXAMPLES[:4]
                    ]
                with gr.Accordion("Add your own report (PDF)", open=False, elem_id="upload"):
                    pdf = gr.File(
                        label=f"PDF with a text layer, up to {MAX_UPLOAD_MB} MB",
                        file_types=[".pdf"],
                    )
                    status = gr.Markdown()
            with gr.Column(scale=2, min_width=320, visible=False, elem_id="panel") as panel:
                gr.HTML("<h2 class='panel-title'>Sources</h2>")
                sources = gr.HTML(NO_PASSAGES, elem_id="sources")

        inputs = [question, mode, chat, history, session]
        outputs = [chat, sources, history, question, welcome, panel, suggestions]
        question.submit(ask, inputs, outputs, api_name="ask")
        for card in cards:
            card.click(lambda text: text, card, question, api_visibility="private").then(
                ask, inputs, outputs, api_visibility="private"
            )
        pdf.upload(upload, [pdf, session], [session, status, pdf], api_name="upload")
        clear.click(reset, None, outputs, api_visibility="private")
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
