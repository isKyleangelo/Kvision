import streamlit as st

from labs.catalog import LABS
from labs import interface as ui

st.set_page_config(page_title="CSST106 Vision Lab", page_icon="🔬", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] {border-right: 1px solid #d9e2e8;}
[data-testid="stMainBlockContainer"] {max-width: 1320px; padding-top: 2.5rem;}
</style>
""", unsafe_allow_html=True)


def home():
    st.caption("CSST106 · PERCEPTION AND COMPUTER VISION")
    st.title("Computer Vision Lab")
    st.write("Run seven experiments, from editing the pixels in an image to labeling objects and regions.")
    for index, ((name, objective), page) in enumerate(zip(LABS, pages), 1):
        st.page_link(page, label=f"{index:02d}  {name}")
        st.caption(objective)


def lab(index):
    name, objective = LABS[index - 1]
    st.caption(f"CSST106 / LAB {index:02d}")
    st.title(name)
    st.write(objective)
    try:
        ui.PAGES[index - 1]()
    except (ValueError, OSError, ui.cv2.error) as error:
        st.error(str(error))


def lab_page(index):
    def show():
        lab(index)

    return show


pages = [st.Page(lab_page(index), title=f"{index:02d} · {name}", url_path=f"lab-{index}")
         for index, (name, _) in enumerate(LABS, 1)]
st.navigation([st.Page(home, title="Overview", default=True), *pages]).run()
