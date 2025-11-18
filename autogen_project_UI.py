import asyncio
import streamlit as st

from autogen_project_backend import run_literature_review

st.set_page_config(page_title="Literature Review Assistant", page_icon="📚")
st.title("📚 Literature Review Assistant")

query = st.text_input("Research Topic")
n_papers = st.slider("Numbers of papers", 1,5,10)

if st.button("Search") and query:
    async def runner()-> None:
        chat_placeholder = st.container()
        async for frame in run_literature_review(topic= query, num_of_papers=n_papers):
            role, *rest = frame.split(":", 1)   ##### everything after the colon goes into a list named rest that is why * is used for, and known as star-unpacking
            if rest:
                content = rest[0].strip()
            else:
                " "

            with chat_placeholder:
                with st.chat_message("assistant"):
                    st.markdown(f"**{role}**: {content}")

    with st.spinner("Working...."):
        try:
            asyncio.run(runner())

        except RuntimeError:
            #Fallback when an event loop is already running
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(runner())

    st.success("Review Completed 😎")
