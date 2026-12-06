"""Streamlit controls for one image, two pipelines."""
import json

import streamlit as st
import streamlit.components.v1 as components

from . import console, signal
from .interface import histogram


PRESETS = {
    "baseline": signal.SETTINGS,
    "noise": {**signal.SETTINGS, "stress": "Sensor noise"},
    "uneven": {**signal.SETTINGS, "stress": "Uneven light"},
}


@st.cache_data
def result(settings):
    return signal.compare(**settings)


def show():
    preset = st.query_params.get("replay", "baseline")
    initial = PRESETS.get(preset, PRESETS["baseline"])
    state = f"signal_guide_{preset}"
    st.caption("GUIDED EXPERIMENT / LABS 03 → 02 → 07")
    st.title("One image, two pipelines.")
    st.write("Both branches see the same target. Only the right branch receives contrast enhancement.")
    st.html('<nav class="signal-replays" aria-label="Saved settings">'
            '<a href="/compare?replay=baseline" target="_self">Baseline replay</a>'
            '<a href="/compare?replay=noise" target="_self">Noise replay</a>'
            '<a href="/compare?replay=uneven" target="_self">Uneven-light replay</a></nav>')

    settings = st.session_state.get(state, initial)
    with st.form(f"{state}_controls"):
        a, b, c = st.columns(3)
        with a:
            stress = st.selectbox("Stress test", signal.STRESSES, index=signal.STRESSES.index(settings["stress"]))
        with b:
            clip = st.slider("CLAHE clip limit", 0.5, 8.0, float(settings["clip"]), .5)
        with c:
            tiles = st.slider("Tiles per axis", 2, 16, int(settings["tiles"]))
        d, e = st.columns(2)
        with d:
            low = st.number_input("Canny low threshold", 0, 500, settings["low"])
        with e:
            high = st.number_input("Canny high threshold", 1, 600, settings["high"])
        submitted = st.form_submit_button("Run both pipelines", type="primary")

    if submitted:
        candidate = dict(clip=clip, tiles=tiles, stress=stress, low=low, high=high)
        if low >= high:
            st.error("Canny low threshold must be lower than high. The last valid result is still shown.")
        else:
            with st.spinner("Running both pipelines; the displayed settings belong to the previous result."):
                result(candidate)
            st.session_state[state] = settings = candidate

    branches, truth = result(settings)
    a, b = branches
    st.caption(f"Displayed: {settings['stress']} · CLAHE {settings['clip']:g}, "
               f"{settings['tiles']}×{settings['tiles']} · Canny {settings['low']}/{settings['high']}")
    with st.container(key="signal-guide-console"):
        components.html(console.comparison(branches, settings), height=695, scrolling=True)
    st.table([
        {"Branch": title, "Otsu IoU": output["iou"], "Missed pixels": output["missed"],
         "Extra pixels": output["extra"], "Canny pixels": output["edge_pixels"], "Otsu cutoff": output["cutoff"]}
        for title, output in zip(("Untreated", "CLAHE"), branches)
    ])
    diff = b["iou"] - a["iou"]
    direction = "improved" if diff > 0 else "reduced" if diff < 0 else "did not change"
    st.write(f"CLAHE **{direction}** foreground IoU ({diff:+.3f}). "
             f"It changed the Canny pixel count from {a['edge_pixels']:,} to {b['edge_pixels']:,}. "
             "More edges can include texture or noise; a higher count is not evidence of better boundaries. "
             "Use Errors to distinguish missed foreground from extra foreground.")
    if b["missed"] > a["missed"]:
        st.warning(f"The enhanced branch missed {b['missed'] - a['missed']:,} more foreground pixels, "
                   "even if another measure improved.")
    with st.expander("Histograms and ground truth", expanded=False):
        st.pyplot(histogram([a["photo"], b["photo"]], labels=("Untreated", "CLAHE")))
        st.image(truth, caption="Known binary mask for the synthetic target", width=390)
    st.download_button("Export measured settings and results", json.dumps(
        {"settings": settings, "branches": [{k: v for k, v in item.items() if not hasattr(v, "shape")}
                                            for item in branches]}, indent=2),
        file_name="signal-comparison.json", mime="application/json")
