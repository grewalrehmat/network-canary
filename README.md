# Digital Canary

An explainable machine-learning demo for network performance degradation, with an optional live packet monitor.

The classifiers train on **synthetic telemetry only**. The live monitor captures packet metadata and reports a separate rule-based signal score; it does not feed live traffic to the synthetic-trained models.

## Run locally

Python 3.10 or newer is recommended. Wireshark must be installed for live packet capture so that `tshark` is available on your PATH.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Live capture

1. Open **Live monitor** and select the active Wi-Fi or Ethernet interface.
2. Enter a fully qualified domain name such as `example.com`, or an IPv4 address.
3. Choose a 10–60 second capture and click **Collect live data**.

An FQDN is resolved to IPv4 once at capture start. The resolved IP is displayed and each ping probe uses that address. While capture is running, the page updates packet-rate and protocol charts, recent packet metadata, interface throughput, and ping readings. You can stop early. CSV downloads are available when the capture finishes.

TShark reads a short 96-byte packet snapshot and the dashboard keeps only timestamp, frame length, and protocol for display and export. It does not write a `.pcap` file or display packet contents, addresses, or ports. Interface counters aggregate all traffic on the selected interface. The entered ping target receives one ICMP probe per second.

The final live score is a **rule-based assessment**, not an ML prediction. It combines average RTT, missed ping probes, and jitter. The demo thresholds are illustrative and are not validated operational limits. Live readings are not used by the synthetic-trained classifiers.

Capture permissions depend on the operating system's Wireshark setup. If TShark reports a permissions error, configure Wireshark capture permissions for your account; do not run the whole Streamlit app as administrator. If all probes time out, choose a reachable target or check whether the network blocks ICMP.

## Synthetic dataset

The checked-in CSV contains 2,400 reproducible synthetic snapshots. Features include latency, packet loss, jitter, bandwidth utilization, signal strength, router CPU, queue depth, and retransmission rate. The binary `degradation_next_5m` target is a documented threshold proxy with randomness near its boundary. It is not a label from real incidents.

Regenerate the sample with:

```bash
python generate_data.py
```

The seed is fixed in the generator. Change the `generate_telemetry(n_rows=..., seed=...)` call to create a different sample.

## Models and evaluation

The dashboard compares Logistic Regression, a depth-limited Decision Tree, and Random Forest on the same stratified train/test split. It reports accuracy, precision, recall, F1, ROC AUC, and a confusion matrix. The overview chooses the model with the highest F1 on the current synthetic holdout; this does not establish real-world performance.

## Project structure

```text
app.py
requirements.txt
generate_data.py
data/synthetic_network_telemetry.csv
src/digital_canary/
  dashboard.py
  data.py
  live.py
  models.py
.streamlit/config.toml
tests/test_project.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The checks cover reproducible data, model training and inference, packet metadata parsing, DNS-to-IPv4 resolution, and live-score calculations. They do not validate the classifiers on real network traffic.

## Limitations

The generated labels and telemetry share the same artificial assumptions. Strong holdout scores show that a model learned patterns in this generator; they do not show that it predicts genuine outages. Real evaluation would need permissioned telemetry, independently verified incident labels, chronological and device-level testing, calibration, alert-cost analysis, and ongoing human review.
