import numpy as np
import streamlit as st
import plotly.graph_objects as go

def render(results: dict) -> None:
    anomaly_score = results["anomaly_score"]
    labels = results["labels"]
    auto_threshold = results["auto_threshold"]
    #train_stats = results["train_stats"]
    T = len(anomaly_score)
    time_idx = np.arange(T)

    st.subheader("Server activity overview")
    st.caption(
        "Check when unusual server activity occurred. "
        "Spikes above the alert threshold may indicate a problem."
    )

    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.metric("Time windows analyzed", 
                     f"{T:,}",
                     help="Number of time windows currently displayed."
    )
        
    col_info2.metric("Alert threshold", f"{auto_threshold:.4f}", 
                     help=(
                    "The saved alert level for this server "
                    "calculated using historical data. "),
    )
    baseline_alerts = int(
        np.count_nonzero(anomaly_score >= auto_threshold)
    )

    col_info3.metric("Flagged windows", 
                    f"{baseline_alerts}",
                    help=(
                        "Number of time windows flagged using the "
                        "default alert threshold. "
                        "This is not the number of separate incidents."
        ),
    )

    st.divider()

    min_slider_val = float(np.min(anomaly_score))
    max_slider_val = float(max(np.max(anomaly_score), auto_threshold) * 1.05)

    if "what_if_threshold" not in st.session_state:
        st.session_state["what_if_threshold"] = float(auto_threshold)
    else:
        if st.session_state["what_if_threshold"] > max_slider_val:
            st.session_state["what_if_threshold"] = max_slider_val
        elif st.session_state["what_if_threshold"] < min_slider_val:
            st.session_state["what_if_threshold"] = min_slider_val

    if "top_k_param" not in st.session_state:
        st.session_state["top_k_param"] = 5

    st.markdown("### Adjust alert sensitivity")
    st.caption(
        "Adjust the alert threshold or the number of sensors "
        "used to calculate the activity score. "
        "These settings help you explore potential problems."
    )
    
    col_slider, col_k, col_btn = st.columns([4, 2, 1])

    with col_k:
        top_k_val = st.slider(
            "Sensors used for scoring",
            min_value=1,
            max_value=38,
            value=st.session_state["top_k_param"],
            step=1,
            key="top_k_param_slider",
            help=(
                "Choose how many of the most unusual sensors "
                "are used to calculate the activity score. "
                "Fewer sensors highlight concentrated deviations. "
                "More sensors provide a broader picture."
            ),
        )
        st.session_state["top_k_param"] = top_k_val

    with col_btn:
        st.write("")
        st.write("") 
        if st.button("🔄 Reset", help="Restore the default alert threshold."):
            st.session_state["what_if_threshold"] = float(auto_threshold)
            st.rerun()

    with col_slider:
        threshold = st.slider(
            "Alert Threshold",
            min_value = min_slider_val,
            max_value = max_slider_val,
            step = float((max_slider_val - min_slider_val) / 500),
            key = "what_if_threshold",
            help=(
                "Lower values flag more activity as unusual. "
                "Higher values reduce the number of alerts."
            ),
        )
    
    st.session_state["global_threshold"] = threshold
    predictions = (anomaly_score >= threshold).astype(int)

    flagged_count = int(np.count_nonzero(predictions))

    st.caption(
        f"Current settings: {flagged_count:,} of {T:,} "
        "time windows flagged."
    )

    st.markdown("### Chart display")

    has_ground_truth = bool(
        results.get("has_ground_truth", False)
    )

    show_ground_truth = st.toggle(
        "Show known anomalies",
        value=False,
        disabled=not has_ground_truth,
        help=(
            "Display previously recorded anomalies for comparison. "
            "These labels are provided with the data, "
            "not detected by the model."
        ),
    )

    if not has_ground_truth:
        st.caption(
            "Ground Truth is only available when the uploaded "
            "CSV contains reference labels."
        )

    fig = go.Figure()

    if show_ground_truth:
        in_anomaly = False
        start_idx = 0

        for i in range(T):
            if labels[i] == 1 and not in_anomaly:
                in_anomaly = True
                start_idx = i

            elif labels[i] == 0 and in_anomaly:
                in_anomaly = False
                fig.add_vrect(
                    x0=start_idx,
                    x1=i,
                    fillcolor="rgba(161,44,123,0.15)",
                    layer="below",
                    line_width=0,
                )

        if in_anomaly:
            fig.add_vrect(
                x0=start_idx,
                x1=T - 1,
                fillcolor="rgba(161,44,123,0.15)",
                layer="below",
                line_width=0,
            )

    fig.add_trace(
        go.Scatter(
            x=time_idx,
            y=anomaly_score,
            mode="lines",
            name="Activity score",
            line=dict(color="#01696f", width=1),
            hovertemplate=(
                "Window=%{x}<br>"
                "Score=%{y:.5f}<extra></extra>"
            ),
        )
    )

    det_idx = time_idx[predictions == 1]
    det_val = anomaly_score[predictions == 1]

    if len(det_idx):
        fig.add_trace(
            go.Scatter(
                x=det_idx,
                y=det_val,
                mode="markers",
                name="Flagged activity",
                marker=dict(
                    color="#a12c7b",
                    size=4,
                    opacity=0.8,
                ),
                hovertemplate=(
                    "Window=%{x}<br>"
                    "Score=%{y:.5f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#a13544",
        annotation_text=f"Alert threshold: {threshold:.4f}",
        annotation_position="top right",
    )

    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=40),
        legend=dict(orientation="h", y=-0.15),
        xaxis_title="Time window",
        yaxis_title=f"Activity score (Top {top_k_val} sensors)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.05)",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )