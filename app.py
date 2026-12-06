from pathlib import Path

import streamlit as st

from labs.catalog import LABS
from labs import interface as ui

LAB_ICONS = ("image", "polyline", "equalizer", "hub", "face", "center_focus_strong", "layers")
LAB_LABELS = ("Image manipulation", "Edge detection", "Contrast & histograms",
              "Feature matching", "PCA & eigenfaces", "Object detection", "Segmentation")


def icon(name):
    return f":material/{name}:"


st.set_page_config(page_title="Kvision", page_icon=icon("visibility"),
                   layout="wide", initial_sidebar_state="auto")
stylesheet = Path(__file__).with_name("assets") / "kvision.css"
st.html(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>")


def home():
    with st.container(key="kvision-hero"):
        st.caption("CSST106 / PERCEPTION & COMPUTER VISION")
        st.title("Kvision")
        st.markdown("**Computer Vision Lab**")
        st.write("Explore how computers see, from the first pixel to a segmented scene.")
        st.page_link(pages[0], label="Start with image manipulation", icon=icon("arrow_forward"))

    st.header("Experiments", anchor="experiments")
    for start in range(0, len(LABS), 2):
        columns = st.columns(2, gap="medium")
        for column, index in zip(columns, range(start, min(start + 2, len(LABS)))):
            name, objective = LABS[index]
            with column, st.container(key=f"kvision-card-{index}"):
                st.caption(f"{icon(LAB_ICONS[index])}  LAB {index + 1:02d}")
                st.page_link(pages[index], label=name, icon=icon("arrow_forward"))
                st.write(objective)


def lab(index):
    name, objective = LABS[index]
    with st.container(key="kvision-lab-intro"):
        st.caption(f"{icon(LAB_ICONS[index])}  LAB {index + 1:02d} / {len(LABS):02d}")
        st.title(name)
        st.write(objective)
    try:
        ui.PAGES[index]()
    except (ValueError, OSError, ui.cv2.error) as error:
        st.error(str(error))


def lab_page(index):
    def show():
        lab(index)

    return show


overview = st.Page(home, title="Kvision", icon=icon("dashboard"), default=True)
pages = [
    st.Page(lab_page(index), title=f"{name} | Kvision", icon=icon(LAB_ICONS[index]),
            url_path=f"lab-{index + 1}")
    for index, (name, _) in enumerate(LABS)
]
active_page = st.navigation([overview, *pages], position="hidden")
with st.sidebar:
    with st.container(key="kvision-brand"):
        st.markdown(f"### {icon('visibility')} Kvision")
        st.caption("CSST106 · Computer Vision")
    st.page_link(overview, label="Overview", icon=icon("dashboard"), width="stretch")
    st.divider()
    for index, (page, label) in enumerate(zip(pages, LAB_LABELS)):
        st.page_link(page, label=f"{index + 1:02d} · {label}", icon=icon(LAB_ICONS[index]),
                     width="stretch")
active_page.run()
