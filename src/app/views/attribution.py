import numpy as np
import streamlit as st
import plotly.graph_objects as go 

def render(results: dict) -> None:
    error_matrix = results["error_matrix"]
    T, F = error_matrix.shape

    st.subheader("🗺️ Sensor map")
    st.caption(
        "Find sensors showing unusual behavior. "
        "Brighter areas indicate larger differences between "
        "actual readings and the model's expected values. "
        "Use the slider to focus on a specific time period."
    )
    
    time_range = st.slider(
        "Time window range",
        min_value=0,
        max_value=T-1,
        value=(0, min(T-1, 3000)),
        step=1,
        key="heatmap_range",
        help=(
            "Select the time windows you want to inspect. "
            "A smaller range makes it easier to spot "
            "individual sensor deviations."
        ),
    )

    t0, t1 = time_range
    error_slice = error_matrix[t0:t1+1, :].T 

    feature_ids = [f"F{i:02d}" for i in range(1, F + 1)]

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=error_slice,
        x=np.arange(t0, t1+1),
        y=feature_ids,
        colorscale="Inferno",
        name="Sensor Deviation",
        hovertemplate="Window=%{x}<br>Sensor=%{y}<br>Difference=%{z:.4f}<extra></extra>",
        showscale=True,
        colorbar=dict(title="Difference", thickness=15)
    ))

    fig.update_layout(
        height=500,
        margin=dict(l=10, r=10, t=10, b=40),
        xaxis_title="Time window index",
        yaxis_title="Sensor ID",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(
            tickmode='array',
            tickvals=feature_ids,
            ticktext=feature_ids,
            autorange='reversed'
        )
    )

    event = st.plotly_chart(
        fig,
        use_container_width=True,
        on_select="rerun",
        key="heatmap_chart",
        config={"displayModeBar": False}
    )

    if event and event.get("selection") and event["selection"].get("points"):
        pt = event["selection"]["points"][0]
        clicked_feat_label = pt.get("y", "F01")
        try:
            clicked_feat_idx = int(clicked_feat_label.replace("F", "")) - 1
            st.session_state["selected_feature"] = clicked_feat_idx
            st.toast(f"Sensor F{clicked_feat_idx + 1:02d} selected! Navigate to the 'Sensor details' tab.")
            st.rerun()
        except ValueError:
            pass