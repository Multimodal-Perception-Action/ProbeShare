"""Convert the selected local raw DROID episodes with the official converter."""

import csv
import json
import subprocess
import sys

from .common import DATA, ROOT, VENDOR, save


def main():
    raw = DATA / "droid/raw"
    converted = DATA / "droid/converted"
    records = json.loads((ROOT / "splits/droid.json").read_text(encoding="utf-8"))
    metadata = {}
    for record in records:
        episode = record["episode"]
        files = list((raw / episode).glob("metadata_*.json"))
        if len(files) != 1 or not (raw / episode / "trajectory.h5").is_file():
            raise FileNotFoundError(f"Check the metadata and trajectory under {episode}")
        metadata[episode] = json.loads(files[0].read_text(encoding="utf-8"))
    index = converted / "dataset_index.csv"
    if not index.exists():
        subprocess.run(
            [
                sys.executable,
                str(VENDOR / "robo_jepa/scripts/data_processing/convert_droid.py"),
                "--src",
                str(raw),
                "--dst",
                str(converted),
                "--workers",
                "6",
            ],
            check=True,
        )
    with index.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(records) or {r["path"] for r in rows} != set(metadata):
        raise ValueError("Converted episodes differ from splits/droid.json")
    temporary = index.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "metadata"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"path": row["path"], "metadata": row["path"]})
    temporary.replace(index)
    save(converted / "aggregated_metadata.json", metadata)
    print(f"Indexed {len(metadata)} DROID trajectories in {converted}")


if __name__ == "__main__":
    main()
