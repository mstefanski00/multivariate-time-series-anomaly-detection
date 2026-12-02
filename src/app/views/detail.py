import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def render(results: dict, raw_data: dict) -> None:
    error_matrix = results["error_matrix"]
    reconstructed = results["reconstructed"]
    T, F = error_matrix.shape
    time_idx = np.arange(T)

    if "selected_feature" not in st.session_state:
        st.session_state["selected_feature"] = 0

    st.subheader("🔎 Sensor details")
    
    feature_ids = [f"F{i:02d}" for i in range(1, F+1)]
    current_selection = int(st.session_state["selected_feature"])
    
    selected_feat_label = st.selectbox(
        "Select a sensor",
        options=feature_ids,
        index=current_selection if current_selection < F else 0,
        help=(
            "Select a sensor to compare its actual readings "
            "with the values reconstructed by the model."
        ),
    )
    
    feat_idx = int(selected_feat_label.replace("F", "")) - 1
    st.session_state["selected_feature"] = feat_idx

    raw_test = raw_data.get("raw_test")
    window_size = results["window_size"]
    last_indices = np.arange(window_size - 1, window_size - 1 + T)
    
    if last_indices[-1] < len(raw_test):
        signal_raw = raw_test[last_indices, feat_idx]
    else:
        signal_raw = np.full(T, np.nan)
        
    recon_feat = reconstructed[:, feat_idx]
    error_feat = error_matrix[:, feat_idx]

    total_error_per_step = error_matrix.sum(axis=1) + 1e-9
    contribution_pct = (error_feat / total_error_per_step) * 100

    st.caption(
        f"**Sensor F{feat_idx + 1:02d}** - "
        "The upper chart compares actual readings with "
        "the model's reconstructed values at the end "
        "of each time window. "
        "The lower chart shows this sensor's share of "
        "the total reconstruction error across all sensors. "
        "A higher percentage means a larger contribution "
        "to the model's reconstruction error, "
        "not necessarily the cause of the problem."
    )

    time_range = st.slider(
        "Time window range",
        min_value=0, max_value=T-1,
        value=(0, min(T-1, 1500)),
        step=1, key="detail_range",
        help=(
            "Select the time period you want to inspect. "
            "Use a smaller range for a closer look."
        ),    
    )
    
    t0, t1 = time_range
    t_slice = time_idx[t0:t1+1]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        row_heights=[0.65, 0.35]
    )

    fig.add_trace(go.Scatter(
        x=t_slice, y=signal_raw[t0:t1+1],
        mode="lines", name="Actual reading",
        line=dict(color="#006494", width=2),
        hovertemplate="Window=%{x}<br>Actual=%{y:.5f}<extra></extra>",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=t_slice, y=recon_feat[t0:t1+1],
        mode="lines", name="Model reconstruction",
        line=dict(color="#e2711d", width=2, dash="dash"),
        hovertemplate="Window=%{x}<br>Reconstructed=%{y:.5f}<extra></extra>",
    ), row=1, col=1)

    contribution_slice = contribution_pct[t0:t1+1]
    bar_colors = np.where(contribution_slice > 20, "#a13544", "#01696f")

    fig.add_trace(go.Bar(
        x=t_slice, y=contribution_slice,
        name="Procentowy udział cechy w błędzie L1",
        marker_color=bar_colors,
        hovertemplate="Window=%{x}<br>Contribution=%{y:.1f}%<extra></extra>",
    ), row=2, col=1)

    fig.update_layout(
        height=550,
        margin=dict(l=10, r=10, t=10, b=40),
        legend=dict(orientation="h", y=-0.15),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        bargap=0.1,
        xaxis2_title="Time window",
    )
    
    fig.update_yaxes(title_text="Sensor reading", row=1, col=1, showgrid=True, gridcolor="rgba(0,0,0,0.05)")
    fig.update_yaxes(title_text="Share of total error", range=[0, 105], row=2, col=1, showgrid=True, gridcolor="rgba(0,0,0,0.05)")

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.caption(
        "Red bars indicate a sensor contribution above 20%. "
        "This is a visual highlight, not a confirmed fault."
    )