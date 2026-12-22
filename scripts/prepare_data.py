"""Prepare and verify the ten SurvSet benchmarks."""
import argparse
import hashlib
import json
from io import StringIO
from pathlib import Path

import pandas as pd
from SurvSet.data import SurvLoader

ROOT = Path(__file__).resolve().parents[1]


def parse_bmi(value):
    if pd.isna(value):
        return value
    whole, _, fraction = str(value).partition(".")
    number = 0.0
    for digit in whole + fraction:
        number = number * 10 + int(digit)
    return number / 10 ** len(fraction)


def prepare(name, raw, features):
    df = pd.read_csv(StringIO(raw.to_csv(index=False)))
    if name == "GBSG2":
        df["bin_horTh"] = df.fac_horTh.map({"no": 0, "yes": 1})
        df["bin_menostat"] = df.fac_menostat.map({"Pre": 0, "Post": 1})
        df["ord_tgrade"] = df.fac_tgrade.map({"I": 1, "II": 2, "III": 3})
    elif name == "colon":
        for key, treatment in zip(("obs", "lev", "lev5fu"), ("Obs", "Lev", "Lev+5FU")):
            df["rx_" + key] = df.fac_rx.eq(treatment).astype(int)
        df["miss_differ"] = df.fac_differ.eq("missing").astype(int)
        df["ord_differ"] = pd.to_numeric(df.fac_differ.mask(df.miss_differ == 1))
    elif name not in {"Pbc3", "TRACE"}:
        if name == "Rossi":
            grouped = df.groupby("pid")
            df = grouped.first()
            df["event"] = grouped.event.max()
            df["time"] = grouped.time2.max()
            df = df.reset_index()
        if name == "Framingham":
            df["num_bmi"] = raw.num_bmi.map(parse_bmi)
        else:
            df["time"] = df.time.astype(float)
        sep = "__" if name in {"Framingham", "Rossi"} else "_"
        for col in df.filter(regex="^fac_"):
            prefix = col + sep
            if any(key.startswith(prefix) for key in features):
                for value in df[col].unique():
                    df[prefix + str(value)] = df[col].eq(value).astype(int)
        df = df[["pid", "event", "time", *features]]
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    out = parser.parse_args().output_dir
    config = json.loads((ROOT / "configs/benchmark.json").read_text())
    loader = SurvLoader()
    outputs = {}
    for name, spec in config.items():
        data = prepare(name, loader.load_dataset(name)["df"], spec["feature_cols"])
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"{name}: SHA-256 mismatch")
        path = out / Path(spec["input"]).name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(path)
        outputs[path] = data
    out.mkdir(parents=True, exist_ok=True)
    for path, data in outputs.items():
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(f"{path.name} OK")


if __name__ == "__main__":
    main()
