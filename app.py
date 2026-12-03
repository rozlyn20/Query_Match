"""QueryMatch - semantic question search and answer recommendation (Streamlit entry point).

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="QueryMatch", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")

from ui import components as c  # noqa: E402
from ui.page_data import data_page  # noqa: E402
from ui.page_explore import explore_page  # noqa: E402
from ui.page_insights import insights_page  # noqa: E402
from ui.page_search import check_page, md, search_page  # noqa: E402
from ui.state import current_workspace  # noqa: E402
from utils import config  # noqa: E402

PAGES = {"Search": search_page, "Check a question": check_page, "Explore": explore_page}
#"Insights": insights_page, "Data": data_page


def main() -> None:
    css = (config.ASSETS_DIR / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    ws = current_workspace()
    requested = st.query_params.get("page", "Search")
    st.session_state.setdefault("nav_page", requested if requested in PAGES else "Search")
    with st.container(key="nav"):
        left, middle, right = st.columns([1.5, 4.5, 2])
        with left:
            md(c.brand())
        with middle:
            page = st.radio("Navigate", list(PAGES), horizontal=True, key="nav_page", label_visibility="collapsed")
        with right:
            md(c.workspace_pill(f"{ws.label}, {len(ws.service.texts):,} questions", ws.kind == "reddit"))
    st.query_params["page"] = page
    PAGES[page](ws)


main()
