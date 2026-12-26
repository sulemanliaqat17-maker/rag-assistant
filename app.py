import streamlit as st

from rag.answer import answer
from rag.corpus import build
from rag.search import Index

st.set_page_config(page_title="RAG Assistant", page_icon="🔎")


@st.cache_resource(show_spinner="Reading Python's documentation...")
def index():
    return Index(build())


st.title("Ask Python's documentation")
st.write("Every answer shows its sources. If the documentation does not cover something, it says so.")

EXAMPLES = ["split a shell command line into arguments safely", "find close matches for a misspelled word",
            "measure how two inputs are correlated", "best recipe for chicken biryani"]
picked = st.pills("Try one", EXAMPLES, default=EXAMPLES[0])
typed = st.text_input("Or ask your own", max_chars=300, placeholder="pick several unique random elements")
question = typed.strip() or picked

if question:
    result = answer(index(), question)
    st.subheader(question[0].upper() + question[1:])
    if result["sources"]:
        for line in result["answer"].split("\n"):
            source, _, text = line.partition(": ")
            with st.container(border=True):
                st.markdown(f"**`{source.split('] ')[-1]}`**")
                st.text(text)
    else:
        st.warning(result["answer"])
    st.progress(min(result["confidence"], 1.0),
                f"Evidence found: {result['confidence']:.0%} (it answers from 36%)")
    with st.expander("Compare the three search methods"):
        for column, method in zip(st.columns(3), ("keyword", "meaning", "hybrid")):
            column.markdown(f"**{'blended' if method == 'hybrid' else method}**")
            for passage, _ in index().search(question, 5, method):
                column.markdown(f"`{passage.id}`")

st.caption("Built by Muhammad Suleman. [Code and results](https://github.com/sulemanliaqat17-maker/rag-assistant)")
