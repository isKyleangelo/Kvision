from pathlib import Path
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from labs.catalog import LABS
from labs import console

LAB_ICONS = ("image", "polyline", "equalizer", "hub", "face", "center_focus_strong", "layers")
LAB_LABELS = ("Image manipulation", "Edge detection", "Contrast & histograms",
              "Feature matching", "PCA & eigenfaces", "Object detection", "Segmentation")


def icon(name):
    return f":material/{name}:"


st.set_page_config(page_title="Kvision", page_icon=icon("graphic_eq"),
                   layout="wide", initial_sidebar_state="auto")
stylesheet = Path(__file__).with_name("assets") / "kvision.css"
st.html(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>")


def home():
    st.html("""
      <header class="signal-heading">
        <div class="signal-identity">
          <span class="signal-course">CSST106 · Perception &amp; Computer Vision</span>
          <h1>Kvision<span aria-hidden="true">.</span></h1>
        </div>
        <div class="signal-deck">
          <p>What does a machine see when it looks at a street?</p>
          <nav aria-label="Start an experiment">
            <a href="#signal-labs" class="signal-primary">Explore the labs ↓</a>
            <a href="/compare?replay=baseline" class="signal-secondary" target="_self">Guided demo ↗</a>
          </nav>
        </div>
      </header>
    """)
    with st.container(key="signal-hero-console"):
        components.html(console.opening(), height=640, scrolling=True)
    st.caption("Street photograph: Ad Meskens / Wikimedia Commons / CC BY-SA 4.0. "
               "The console compares saved OpenCV and model results.")
    st.html('<div class="index-title" id="signal-labs"><h2>Seven experiments</h2><span>01 — 07</span></div>')
    rows = []
    replays = {2: "?replay=street", 6: "?replay=street", 7: "?replay=street"}
    for index, (name, objective) in enumerate(LABS, 1):
        source = console.bundled(f"thumb-{index}.jpg")
        rows.append(f'<a class="signal-card" href="/lab-{index}{replays.get(index, "")}" target="_self">'
                    f'<div class="signal-card-image"><img loading="lazy" src="{source}" alt=""></div>'
                    f'<span class="signal-card-index">LAB {index:02d}</span>'
                    f'<strong>{escape(name)}</strong><span class="signal-objective">{escape(objective)}</span>'
                    '<span class="signal-arrow" aria-hidden="true">↗</span></a>')
    st.html('<div class="signal-gallery">' + "".join(rows) + '</div>')


def lab(index):
    from labs import interface as ui

    name, objective = LABS[index]
    with st.container(key="kvision-lab-intro"):
        st.caption(f"{icon(LAB_ICONS[index])}  LAB {index + 1:02d} / {len(LABS):02d}")
        st.title(name)
        st.write(objective)
    try:
        ui.PAGES[index]()
    except (ValueError, OSError, ui.cv2.error) as error:
        st.error(str(error))


def guide():
    from labs.guided import show

    show()


def lab_page(index):
    def show():
        lab(index)

    return show


overview = st.Page(home, title="Kvision", icon=icon("graphic_eq"), default=True)
guided = st.Page(guide, title="Two pipelines | Kvision", icon=icon("compare"), url_path="compare")
pages = [
    st.Page(lab_page(index), title=f"{name} | Kvision", icon=icon(LAB_ICONS[index]),
            url_path=f"lab-{index + 1}")
    for index, (name, _) in enumerate(LABS)
]
active_page = st.navigation([overview, guided, *pages], position="hidden")
with st.sidebar:
    with st.container(key="kvision-brand"):
        st.markdown(f"### {icon('graphic_eq')} Kvision")
        st.caption("CSST106 / Computer Vision")
    st.page_link(overview, label="Image console", icon=icon("dashboard"), width="stretch")
    st.page_link(guided, label="Guided comparison", icon=icon("compare"), width="stretch")
    st.divider()
    for index, (page, label) in enumerate(zip(pages, LAB_LABELS)):
        st.page_link(page, label=f"{index + 1:02d} · {label}", icon=icon(LAB_ICONS[index]),
                     width="stretch")
active_page.run()
