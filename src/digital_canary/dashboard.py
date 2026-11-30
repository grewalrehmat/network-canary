"""Digital Canary: an explainable undergraduate ML demonstration."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from .data import FEATURES, FEATURE_LABELS, TARGET, generate_telemetry
from .live import LiveCaptureSession, available_interfaces, live_assessment, live_summary
from .models import feature_importance, predict_one, train_and_compare

ROOT = Path(__file__).resolve().parents[2]

st.set_page_config(page_title="Digital Canary | Network health", layout="wide")

st.markdown("""
<style>
.block-container {max-width:1440px; padding:1.5rem 2rem 3rem;}
[data-testid="stAppViewContainer"] {background:#0B111B;}
[data-testid="stHeader"] {background:rgba(11,17,27,.92);}
[data-testid="stSidebar"] {background:#0E1723; border-right:1px solid #243247;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {color:#E8F0F6; font-size:1rem; letter-spacing:.12em;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#162437,#111B29); padding:16px 18px; border:1px solid #26384D; border-top:2px solid #335B67; border-radius:9px; box-shadow:0 3px 12px #00000018;}
[data-testid="stMetricLabel"] {color:#A9B9C8;}
[data-testid="stMetricValue"] {color:#F0F5F8;}
.hero {position:relative; overflow:hidden; padding:26px 30px; border:1px solid #2A4755; border-radius:11px; background:linear-gradient(112deg,#142238 0%,#14333A 100%); margin-bottom:22px;}
.hero:after {content:""; position:absolute; width:190px; height:190px; right:-45px; top:-95px; border:1px solid #7EDCC51C; border-radius:50%; box-shadow:0 0 0 24px #7EDCC508,0 0 0 48px #7EDCC505;}
.hero h1 {margin:0 0 7px; letter-spacing:-.04em; color:#F4F8FA; font-size:2.1rem;}
.hero p {color:#C2D0DA; margin:0; font-size:1rem;}
.tag {display:inline-block; color:#92E4D6; background:#17333A; border:1px solid #315B61; padding:4px 9px; border-radius:4px; font-size:.7rem; letter-spacing:.09em; margin-bottom:10px;}
.note {padding:14px 16px; background:#12212D; border:1px solid #263B4B; border-left:4px solid #52D2C1; border-radius:6px; color:#CFDCE5;}
div[data-testid="stForm"] {background:#101A27; border:1px solid #26384B; border-radius:10px; padding:1rem;}
div[data-testid="stAlert"] {border-radius:8px;}
button[kind="primary"] {font-weight:650;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(n_rows: int, seed: int):
    csv = ROOT / "data" / "synthetic_network_telemetry.csv"
    if n_rows == 2400 and seed == 42 and csv.exists():
        return pd.read_csv(csv)
    return generate_telemetry(n_rows=n_rows, seed=seed)


@st.cache_resource
def fit_models(frame, test_size: float, seed: int):
    return train_and_compare(frame, test_size=test_size, seed=seed)


@st.fragment(run_every=1)
def live_capture_panel():
    session = st.session_state.get("live_capture_session")
    if session is None:
        st.info("Choose an interface and click **Collect live data** to begin.")
        return

    snapshot = session.snapshot()
    elapsed = snapshot["elapsed_s"]
    progress = min(1.0, elapsed / session.duration_s)
    st.progress(progress, text=f"{'Collecting packets' if snapshot['active'] else 'Capture complete'} · {elapsed:.0f} / {session.duration_s} seconds")
    st.caption(f"Interface: {session.interface} · Target: {session.target} · Resolved IPv4: {session.target_ip}")
    if snapshot["active"]:
        if st.button("Stop collection", type="secondary", key="stop-live-capture"):
            session.stop()
            st.rerun()

    packets = pd.DataFrame(snapshot["packets"])
    telemetry = pd.DataFrame(snapshot["telemetry"])
    pps = snapshot["packet_total"] / max(elapsed, 1.0)
    latest_rate = float(telemetry["rx_mbps"].iloc[-1] + telemetry["tx_mbps"].iloc[-1]) if not telemetry.empty else 0.0
    if not telemetry.empty:
        summary = live_summary(snapshot["telemetry"])
        cols = st.columns(5)
        cols[0].metric("Packets collected", f"{snapshot['packet_total']:,}", f"{pps:.1f} packets/sec")
        cols[1].metric("Current interface rate", f"{latest_rate:.3f} Mbps")
        cols[2].metric("Mean ping RTT", "—" if pd.isna(summary["rtt_avg_ms"]) else f"{summary['rtt_avg_ms']:.1f} ms")
        cols[3].metric("Missed ping probes", f"{summary['packet_loss_pct']:.0f}%")
        cols[4].metric("Ping jitter", "—" if pd.isna(summary["jitter_ms"]) else f"{summary['jitter_ms']:.1f} ms")
    else:
        cols = st.columns(2)
        cols[0].metric("Packets collected", f"{snapshot['packet_total']:,}")
        cols[1].metric("Packet activity", f"{pps:.1f} packets/sec")

    if not packets.empty:
        per_second = pd.DataFrame(snapshot["packets_per_second"].items(), columns=["epoch_second", "Packets"])
        per_second["second"] = pd.to_datetime(per_second["epoch_second"], unit="s", utc=True)
        fig = px.area(per_second, x="second", y="Packets", title="Packets arriving during capture", color_discrete_sequence=["#57d3b2"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Capture time (UTC)", yaxis_title="Packets / second")
        st.plotly_chart(fig, use_container_width=True)
        if snapshot["protocols"]:
            protocol_counts = pd.DataFrame(snapshot["protocols"].items(), columns=["Protocol", "Packets"]).sort_values("Packets", ascending=False)
            protocol_chart = px.bar(protocol_counts.head(8), x="Protocol", y="Packets", title="Protocols seen", color="Protocol", color_discrete_sequence=["#57d3b2", "#8ab8ff", "#ff927c", "#c99aff"])
            protocol_chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
            st.plotly_chart(protocol_chart, use_container_width=True)
        st.markdown("**Latest packet metadata** · timestamp, frame size, and protocol only")
        st.dataframe(packets.tail(20).drop(columns=["epoch_second"], errors="ignore"), hide_index=True, use_container_width=True)
    elif snapshot["active"]:
        st.caption("Waiting for packets on this interface… generate normal traffic if it is idle.")
    elif not snapshot["error"]:
        st.warning("No packets were seen. Choose the active interface, generate a little traffic, and try again.")

    if snapshot["error"]:
        st.error(snapshot["error"])

    if not snapshot["active"]:
        result = live_assessment(snapshot["telemetry"])
        st.markdown("### Live sample result")
        st.caption("This is a transparent rule-based signal score from live ping latency, missed probes, and jitter. It is not an ML prediction and does not use the synthetic model.")
        if result["score"] is None:
            st.warning("Could not score this sample because no ping replies arrived. The packet capture may still be useful to show.")
        else:
            result_cols = st.columns([1, 2])
            result_cols[0].metric("Live signal score", f"{result['score']} / 100")
            result_cols[1].progress(result["score"] / 100, text=result["label"])
            st.caption("Score weighting: 40% average RTT, 40% missed ping probes, 20% jitter. Demo thresholds only; this is not a trained ML prediction.")
        if not telemetry.empty:
            tele_csv = telemetry.to_csv(index=False).encode()
            st.download_button("Download live telemetry CSV", tele_csv, file_name="digital_canary_live_telemetry.csv", mime="text/csv")
        if not packets.empty:
            packet_csv = packets.drop(columns=["epoch_second"], errors="ignore").to_csv(index=False).encode()
            st.download_button("Download captured packet metadata CSV", packet_csv, file_name="digital_canary_packet_metadata.csv", mime="text/csv")
        if st.button("Clear this capture", key="clear-live-capture"):
            st.session_state["live_capture_session"] = None
            st.rerun()




def main():
    with st.sidebar:
        st.markdown("## DIGITAL CANARY")
        st.caption("Network performance monitoring demo")
        page = st.radio("Explore", ["Overview", "Explore telemetry", "Live monitor", "Try a prediction", "Compare models", "About project"], label_visibility="collapsed")
        st.divider()
        st.markdown("**Customize this demo**")
        row_count = st.select_slider("Synthetic snapshots", options=[1200, 2400, 3600, 4800], value=2400, format_func=lambda n: f"{n:,} rows")
        data_seed = st.number_input("Data seed", min_value=1, max_value=999, value=42, step=1, help="Change the seed to generate another reproducible synthetic dataset.")
        test_fraction = st.slider("Test set size", min_value=15, max_value=35, value=25, step=5, format="%d%%")
        st.caption("Changing these controls regenerates data or retrains the models. Results may change with the sample.")
        st.divider()
        st.markdown("**Data source**")
        st.caption(f"Generated synthetic telemetry · {row_count:,} snapshots · seed {data_seed}")
        st.caption("Live capture starts only when requested.")


    data = load_data(int(row_count), int(data_seed))
    runs, score_table, split = fit_models(data, test_fraction / 100, int(data_seed))
    x_test, y_test = split
    winner = score_table["F1 score"].idxmax()
    best_run = runs[winner]

    st.markdown('<div class="hero"><span class="tag">UNDERGRADUATE ML PROJECT · SYNTHETIC DATA</span><h1>Digital Canary</h1><p>Can ordinary network measurements give an early warning of performance degradation?</p></div>', unsafe_allow_html=True)

    if page == "Overview":
        positives = int(data[TARGET].sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Telemetry snapshots", f"{len(data):,}")
        c2.metric("Synthetic warnings", f"{positives:,}", f"{positives / len(data):.1%} of rows")
        c3.metric("Top model by holdout F1", winner)
        c4.metric("Holdout ROC AUC", f"{best_run.metrics['ROC AUC']:.3f}")
        st.subheader("A quick read on network health")
        left, right = st.columns([1.3, 1])
        with left:
            show = data.copy()
            show["Warning label"] = show[TARGET].map({0: "No warning", 1: "Degradation"})
            fig = px.scatter(show.iloc[::4], x="timestamp_utc", y="latency_ms", color="Warning label",
                             color_discrete_map={"No warning": "#58d4b3", "Degradation": "#ff806f"},
                             labels={"timestamp_utc": "Synthetic snapshot time", "latency_ms": "Latency (ms)"},
                             title="Latency across generated snapshots (every fourth row)")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fi = feature_importance(best_run.model).sort_values()
            fi.index = [FEATURE_LABELS[i] for i in fi.index]
            fig = px.bar(x=fi.values, y=fi.index, orientation="h", labels={"x": "Relative importance", "y": ""}, title=f"What {winner} learned")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="note"><b>How to read this:</b> the model estimates the chance of a synthetic degradation label in the next five-minute window. The labels are generated from documented thresholds; this is a learning demo, not a validated network monitoring product.</div>', unsafe_allow_html=True)

    elif page == "Explore telemetry":
        st.subheader("Explore the generated measurements")
        st.caption("Each row is a synthetic five-minute snapshot. Filter the charts to see how measurements relate to the demo warning label.")
        label_filter = st.multiselect("Show label groups", ["No warning", "Degradation"], default=["No warning", "Degradation"])
        view = data.copy()
        view["Label"] = view[TARGET].map({0: "No warning", 1: "Degradation"})
        view = view[view["Label"].isin(label_filter)]
        a, b = st.columns(2)
        with a:
            fig = px.histogram(view, x="latency_ms", color="Label", barmode="overlay", opacity=.72,
                               color_discrete_map={"No warning": "#58d4b3", "Degradation": "#ff806f"},
                               labels={"latency_ms": "Latency (ms)"}, title="Latency distribution")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with b:
            fig = px.scatter(view.iloc[::3], x="bandwidth_utilization_pct", y="packet_loss_pct", color="Label",
                             color_discrete_map={"No warning": "#58d4b3", "Degradation": "#ff806f"},
                             labels={"bandwidth_utilization_pct": "Bandwidth use (%)", "packet_loss_pct": "Packet loss (%)"}, title="Congestion and packet loss")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Feature guide**")
        st.dataframe(pd.DataFrame({"Measurement": [FEATURE_LABELS[f] for f in FEATURES], "Meaning": [
            "Round-trip response time", "Packets that did not arrive", "Variation in packet delay", "Share of available link capacity in use",
            "Received signal power; more negative is weaker", "Router processor utilization", "Packets waiting in the router queue", "Packets sent again after a delivery issue"
        ]}), hide_index=True, use_container_width=True)
        st.dataframe(view[["timestamp_utc", *FEATURES, TARGET]].head(15), hide_index=True, use_container_width=True)
        st.download_button("Download synthetic CSV", data.to_csv(index=False).encode(), file_name="synthetic_network_telemetry.csv", mime="text/csv")

    elif page == "Try a prediction":
        st.subheader("Try a single network snapshot")
        st.write("Adjust any measurement to update the score instantly. Or load a sample profile to see the prediction move.")
        profile = st.selectbox("Quick start profile", ["Balanced sample", "Healthy link", "Congested link", "Weak signal"], index=0)
        presets = {
            "Balanced sample": [95.0, 1.2, 22.0, 78.0, -68.0, 66.0, 55.0, 2.0],
            "Healthy link": [35.0, 0.1, 5.0, 42.0, -49.0, 30.0, 10.0, 0.2],
            "Congested link": [235.0, 5.5, 62.0, 98.0, -75.0, 96.0, 190.0, 8.0],
            "Weak signal": [115.0, 2.8, 34.0, 67.0, -96.0, 54.0, 48.0, 4.5],
        }
        start = presets[profile]
        left, right = st.columns(2)
        with left:
            latency = st.slider("Latency (ms)", 5.0, 350.0, start[0], 1.0, key=f"latency-{profile}")
            loss = st.slider("Packet loss (%)", 0.0, 18.0, start[1], 0.1, key=f"loss-{profile}")
            jitter = st.slider("Jitter (ms)", 0.2, 110.0, start[2], 0.5, key=f"jitter-{profile}")
            utilization = st.slider("Bandwidth use (%)", 5.0, 100.0, start[3], 1.0, key=f"utilization-{profile}")
        with right:
            signal = st.slider("Signal strength (dBm)", -100.0, -30.0, start[4], 1.0, help="More negative values mean a weaker signal.", key=f"signal-{profile}")
            cpu = st.slider("Router CPU (%)", 4.0, 100.0, start[5], 1.0, key=f"cpu-{profile}")
            queue = st.slider("Queue depth (packets)", 0.0, 300.0, start[6], 1.0, key=f"queue-{profile}")
            retrans = st.slider("Retransmissions (%)", 0.0, 25.0, start[7], 0.1, key=f"retrans-{profile}")
        chosen = st.selectbox("Model", list(runs), index=list(runs).index(winner))
        values = dict(zip(FEATURES, [latency, loss, jitter, utilization, signal, cpu, queue, retrans]))
        probability = predict_one(runs[chosen].model, values)
        st.markdown("---")
        a, b = st.columns([1, 2])
        a.metric("Estimated synthetic warning score", f"{probability:.0%}")
        b.progress(probability, text="Model score for the generated warning label")
        if probability >= .65:
            st.error("Higher estimated risk in the demo. Review the input measurements and the model's limitations.")
        elif probability >= .35:
            st.warning("Intermediate estimated risk in the demo. This score is uncertain near the model boundary.")
        else:
            st.success("Lower estimated risk in the demo. A low score does not guarantee a healthy real network.")
        st.caption(f"Model: {chosen}. This is a model score learned from synthetic labels, not a calibrated real-world probability or operational alert.")

    elif page == "Compare models":
        st.subheader("Compare three classical classifiers")
        st.caption(f"All models use the same stratified {100 - test_fraction}%/{test_fraction}% train/test split. The holdout set is not used to fit the models.")
        st.dataframe(score_table.style.format("{:.3f}"), use_container_width=True)
        metric = st.selectbox("Chart metric", list(score_table.columns), index=3)
        fig = px.bar(score_table.reset_index(), x="Model", y=metric, color="Model", text_auto=".3f", title=f"Holdout {metric}", color_discrete_sequence=["#57d3b2", "#72a7ff", "#ff9a76"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False, yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        selected = st.selectbox("Inspect confusion matrix for", list(runs), index=list(runs).index(winner))
        run = runs[selected]
        from sklearn.metrics import confusion_matrix
        tn, fp, fn, tp = confusion_matrix(run.y_test, run.probabilities >= .5, labels=[0, 1]).ravel()
        matrix = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: no warning", "Actual: warning"], columns=["Predicted: no warning", "Predicted: warning"])
        st.dataframe(matrix, use_container_width=True)
        st.markdown("**Metric cheat sheet**")
        st.markdown("- **Precision:** of the predicted warnings, how many matched the synthetic label?\n- **Recall:** of the synthetic warnings, how many did the model catch?\n- **F1:** a balance of precision and recall.\n- **ROC AUC:** how well the model ranks positive rows above negative rows across thresholds.\n- **Accuracy:** share of all predictions that matched the synthetic label.")
        st.caption("For early warning, recall matters because missed events can be costly; precision matters because too many false alerts can be noisy. The best F1 model here is only the best on this synthetic holdout.")

    elif page == "Live monitor":
        st.subheader("Collect live data")
        st.write("Start a short Wireshark-powered capture and watch packet activity, interface rates, and ping quality update while it runs.")
        st.markdown('<div class="note"><b>Packet details shown:</b> timestamp, frame size, and protocol. The app does not save a packet capture file or show packet contents, IP addresses, or ports. TShark keeps only a short 96-byte packet snapshot while decoding. A live, rule-based signal score appears when capture finishes; it is separate from the synthetic ML models.</div>', unsafe_allow_html=True)
        capture_session = st.session_state.get("live_capture_session")
        capture_active = capture_session is not None and capture_session.snapshot()["active"]
        if not capture_active:
            try:
                interfaces = available_interfaces()
            except RuntimeError as exc:
                interfaces = []
                st.error(str(exc))
            if not interfaces:
                st.info("No local interfaces are available. Install the project requirements and check Wi-Fi / Ethernet status.")
            else:
                with st.form("live_sample_form"):
                    selected_interface = st.selectbox("Network interface", interfaces, help="Choose your active Wi-Fi or Ethernet interface.")
                    ping_target = st.text_input("FQDN or IPv4 address", value="one.one.one.one", help="Enter a fully qualified domain name. Digital Canary resolves its IPv4 address once and pings that address for the whole capture.")
                    sample_duration = st.select_slider("Capture duration", options=[10, 15, 20, 30, 45, 60], value=20, format_func=lambda n: f"{n} seconds")
                    start_capture = st.form_submit_button("Collect live data", type="primary")
                if start_capture:
                    try:
                        st.session_state["live_capture_session"] = LiveCaptureSession(selected_interface, ping_target, sample_duration)
                        st.rerun()
                    except (ValueError, RuntimeError, OSError) as exc:
                        st.error(str(exc))
        live_capture_panel()

    else:
        st.subheader("About the project")
        st.markdown("""
    **Question.** Can a classical machine-learning model use common network telemetry to flag likely degradation in the next five-minute window?

    **Workflow.** Generate correlated synthetic measurements → create a simple threshold-based demo label → split into training and test sets → train three models → compare held-out metrics → explain the selected model and try a sample prediction.

    **Why synthetic?** This project is reproducible and does not expose private network data. It is also deliberately honest: the data is generated by code and the target is a proxy rule, so these scores do not show that the model works on a real network.

    **Models.** Logistic Regression provides a simple linear baseline. A shallow Decision Tree gives human-readable splits. Random Forest averages many trees and can capture interactions. All have beginner-friendly settings and are compared on the same test rows.

    **Live monitor.** The opt-in live page streams packet timestamp / size / protocol metadata, samples interface counters and ping response, and shows a rule-based result after capture. These readings are displayed separately and are never passed to models trained on synthetic data.
    """)

    st.caption("Digital Canary · Synthetic ML data · Optional live local interface sample")
