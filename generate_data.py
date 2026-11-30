"""Regenerate the checked-in synthetic dataset: python generate_data.py"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from digital_canary.data import generate_telemetry

output = Path(__file__).parent / "data" / "synthetic_network_telemetry.csv"
output.parent.mkdir(exist_ok=True)
generate_telemetry().to_csv(output, index=False)
print(f"Wrote {output} (synthetic demo data)")
