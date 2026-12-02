import streamlit as st
import torch

from src.config import load_config
from src.inference.loader import list_machines
from src.app.cache import load_pretrained_cached, run_inference_cached
from src.app.helpers import machine_display_name, model_display_name
import src.app.views.overview as view_overview
import src.app.views.attribution as view_attribution
import src.app.views.detail as view_detail


st.set_page_config(
    page_title="SMD Server Monitor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


config = load_config()
available_machines = list_machines(config)


with st.sidebar:
    st.title("🔍 SMD Anomaly Analyzer")
    st.caption("Check server activity and find sensors that may need attention.")
    st.divider()

    st.markdown("### Select server")

    if not available_machines:
        st.error(
            "No trained models available. "
            "Run `python scripts/train_all.py` to train models for all machines."
        )
        st.stop()

    machine_labels = {stem: machine_display_name(stem) for stem in available_machines}
    model_labels = {stem: model_display_name(stem) for stem in available_machines}

    selected_stem = st.selectbox(
        "Server",
        options=available_machines,
        format_func=lambda s: machine_labels[s],
        help=(
            "Select a server for inspection. "
            "Make sure to upload a CSV file with data from the same server for analysis."
        ),
    )

    st.divider()

    st.markdown("### Upload readings")
    uploaded_test = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help=(
            "Upload monitoring data from the selected server. "
            "The file should contain 38 sensor readings and an optional 'label' column per row."
        ),
    )

    st.divider()

    st.markdown("**What you can check**")
    st.markdown(
        """
        1. 📈 **Overview** — see when unusual activity occurred.
        2. 🗺️ **Sensor heatmap** — find sensors showing the largest deviations.
        3. 🔎 **Sensor details** — compare actual readings with reconstructed values.
        """
    )


with st.spinner(f"Loading {machine_labels[selected_stem]}..."):
    try:
        model, scaler, threshold, train_stats = load_pretrained_cached(
            selected_stem, config
        )
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

st.sidebar.success(f"✅ Model loaded: {model_labels[selected_stem]}")


if uploaded_test is None:
    st.info(
        "Select a server and upload a CSV file to begin."
    )

    st.subheader(f"Loaded model: {model_labels[selected_stem]}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Server", machine_labels[selected_stem])
    col2.metric("Alert threshold", f"{threshold:.5f}",
                 help=(
                     "An alert is triggered when the anomaly score "
                     " exceeds this level. The threshold is calculated "
                     "using historical server data."
                    ),
                )
    if train_stats:
        col3.metric(
            "Reference level",
            # f"{train_stats.get('mean', 0):.4f} ± {train_stats.get('std', 0):.4f}",
            f"{train_stats.get('base_threshold', 0)}",
            help=(
                "A reference level is calculated from historical data "
                "and used to determine the alert threshold."
            ),
        )
    st.stop()

with st.spinner("Loading..."):
    try:
        results, raw_test_data = run_inference_cached(
            stem=selected_stem,
            _model=model,
            _device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            _scaler=scaler,
            file_bytes_test=uploaded_test.getvalue(),
            filename=uploaded_test.name,
            config=config,
            threshold=threshold,
            train_stats=train_stats,
            top_k=st.session_state.get("top_k_param", 5),
        )
    except Exception as e:
        st.error(f"Could not analyze the file: {e}")
        st.stop()


tab1, tab2, tab3 = st.tabs([
    "📈 Overview",
    "🗺️ Sensor heatmap",
    "🔎 Sensor details",
])

with tab1:
    view_overview.render(results)

with tab2:
    view_attribution.render(results)

with tab3:
    view_detail.render(results, raw_test_data)