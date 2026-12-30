"""The demo: pretrained models before and after LoRA, and the small TadeuszGPT writing live.

uv run streamlit run app.py
"""

import json
from html import escape

import streamlit as st
import torch

from tadeusz.beniowski import replace_unknown
from tadeusz.data import ROOT, build_vocab, decode, encode, load_text
from tadeusz.generate import generate
from tadeusz.model import CHECKPOINT, MiniGPT, load_model

POETS = {
    "Adam Mickiewicz, Pan Tadeusz": CHECKPOINT,
    "Juliusz Słowacki, Beniowski": ROOT / "tadeusz_gpt_beniowski.pt",
}
PRETRAINED = {  # the names of the saved results, the best model first
    "Bielik 4.5B, Polish": "4_bielik_4.5b",
    "Bielik 1.5B, Polish": "4_bielik_1.5b",
    "Qwen3 1.7B, multilingual": "4_qwen3_1.7b",
}
LENGTH = 400  # characters
POEM_STYLE = (
    "font-family: 'Source Serif 4', serif; font-size: 1.1rem; line-height: 1.6; "
    "white-space: pre-wrap; overflow-wrap: anywhere"
)


@st.cache_resource
def get_model(poet: str) -> MiniGPT:
    """Load the weights once and keep them for all visitors."""
    return load_model(POETS[poet])


@st.cache_data
def get_vocab() -> tuple[dict[str, int], dict[int, str]]:
    """The 87 characters the small model knows."""
    return build_vocab(load_text())


@st.cache_data
def read_result(name: str) -> dict:
    """Read a saved result."""
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def show_poem(prompt: str, continuation: str) -> None:
    """Show the prompt in bold and what the model added, with its line breaks and indents."""
    # The text comes from a visitor or a model, so it is escaped before it goes into the page.
    # An empty line would end the HTML block, so line breaks become <br>.
    added = escape(continuation.rstrip()).replace("\n", "<br>")
    st.markdown(f'<div style="{POEM_STYLE}"><b>{escape(prompt)}</b>{added}</div>', unsafe_allow_html=True)


def show_pretrained() -> None:
    """The saved texts of the large models, side by side."""
    st.header("Before and after LoRA")
    st.write(
        "Large pretrained models meet Juliusz Słowacki's *Beniowski*. Each one stays frozen, "
        "and only the small LoRA matrices next to it learn the poem."
    )
    name = st.selectbox("Model", list(PRETRAINED))
    result, samples = read_result(PRETRAINED[name]), read_result(f"{PRETRAINED[name]}_samples")
    trained, minutes = result["training"]["trainable"] / 1e6, result["training"]["seconds"] / 60
    st.caption(f"{trained:.1f} million numbers trained in {minutes:.0f} minutes on a free GPU.")
    prompt = st.selectbox("Opening line", samples["prompts"])
    i = samples["prompts"].index(prompt)
    for column, title, key in zip(
        st.columns(2, gap="large"), ("Before", "After LoRA"), ("untuned", "lora"), strict=True
    ):
        with column:
            st.subheader(title)
            st.caption(f"Loss per character on unseen cantos: {result['test_loss'][key]:.3f}")
            show_poem(prompt, "\n" + samples[key][i].removeprefix(prompt).removeprefix(" ").lstrip("\n"))
    st.caption(
        "Generated text, not Słowacki. These models need a GPU to write quickly, so the texts are saved: "
        "the first one for each of ten prompts fixed before training. Lower loss is better."
    )


def show_tadeusz() -> None:
    """The small model, writing live."""
    st.header("TadeuszGPT, live")
    st.write(
        "A character-level GPT with 633 thousand parameters, built from scratch in PyTorch. "
        "It learned the look of the verse, not its meaning."
    )
    with st.form("write"):
        poet = st.selectbox("Poet", list(POETS))
        prompt = st.text_input("Opening line, in Polish", "Litwo! Ojczyzno", max_chars=100)
        temperature = st.slider("Temperature: higher is more random", 0.3, 1.2, 0.8, 0.1)
        pressed = st.form_submit_button("Write", type="primary")
    if not pressed:
        return

    stoi, itos = get_vocab()
    known = replace_unknown(prompt)[0]
    unknown = sorted(set(known) - set(stoi))
    known = "".join(c for c in known if c in stoi).strip()
    if unknown:
        st.info(f"The model has never seen these characters, so it skipped them: {' '.join(unknown)}")
    if not known:
        st.warning("Write at least one Polish letter to start from.")
        return
    torch.seed()  # a new text every time
    with st.spinner("Writing..."):
        ids = generate(get_model(poet), encode(known, stoi), LENGTH, temperature)
    show_poem(known, decode(ids, itos)[len(known) :])
    st.caption("Generated text, not a poem by the poet.")


torch.set_num_threads(1)  # the model is so small that sharing the work between cores slows it down
st.set_page_config(page_title="TadeuszGPT", page_icon=":material/menu_book:", layout="wide")
st.title("TadeuszGPT")
st.write(
    "Can a language model learn a poet's style? "
    "[Code and results](https://github.com/michallitwin/tadeusz-gpt) · "
    "[The best model](https://huggingface.co/majkelo33/bielik-4.5b-beniowski-lora)"
)
show_pretrained()
st.divider()
show_tadeusz()
