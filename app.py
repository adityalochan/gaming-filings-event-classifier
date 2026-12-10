"""Gradio page: paste a gaming company's 8-K press release, get its event type.

Settings come from the environment, as on a deployed Space:
    MODEL_VERSION  version in registry/ to serve, e.g. v0001 (default: latest)
    MODEL_ROOT     folder of versions (default: registry/ from configs/base.yaml)

Run from the repository root:  python app.py
"""

from __future__ import annotations

import gradio as gr

from filings.config import load_env
from filings.predictor import get_model, model_settings, predict
from filings.registry import IntegrityError, VersionNotFound

EXAMPLE = (
    "Acme Gaming Reports Third Quarter 2026 Results. Revenue increased 11% to "
    "$817 million and net income was $64 million, compared with the third "
    "quarter of 2025. The company raised its full year outlook for adjusted "
    "EBITDA and will host a conference call to discuss the results."
)


def answer(text: str) -> dict:
    """Label probabilities for gr.Label, or a clear message instead of a traceback."""
    try:
        result = predict(text)
    except ValueError as err:  # empty, too short or too long text
        raise gr.Error(str(err)) from None
    except (VersionNotFound, IntegrityError) as err:  # no usable model
        raise gr.Error(f"The model could not be loaded. {err}") from None
    return result["probabilities"]


def version_line() -> str:
    try:
        _, meta = get_model()
    except (VersionNotFound, IntegrityError) as err:
        return f"No model loaded: {err}"
    return f"Model {meta['version']} ({meta['model']}), saved {meta['created']}"


def build_app() -> gr.Interface:
    return gr.Interface(
        fn=answer,
        inputs=gr.Textbox(
            label="Press release text", lines=12, placeholder="Paste the text here"
        ),
        outputs=gr.Label(label="Event type", num_top_classes=5),
        examples=[[EXAMPLE]],
        title="Gaming 8-K event classifier",
        description=(
            "Suggests the event type of a gaming company's 8-K press release: "
            "earnings, partnership_contract, leadership, m_and_a or other. "
            "A feasibility prototype trained on public SEC filings; a person "
            f"should check the label. {version_line()}."
        ),
        flagging_mode="never",
    )


def main() -> None:
    load_env()
    root, version = model_settings()
    print(f"Starting app: MODEL_VERSION={version}, MODEL_ROOT={root or 'registry'}")
    print(version_line())
    build_app().launch()  # host and port: GRADIO_SERVER_NAME / GRADIO_SERVER_PORT


if __name__ == "__main__":
    main()
