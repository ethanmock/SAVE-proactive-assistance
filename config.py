"""Central configuration: data paths.

Every path used by the pipeline is defined here and can be overridden with an
environment variable, so the code is portable across machines without editing any
script.

    APA_CASAS_DIR  directory of CASAS HH labeled csv files (hh*.csv)
    APA_AC_DIR     directory of AndroidControl train-*.parquet shards

FingerTip has no path here: its upstream predictor is not shipped (see README),
and the FingerTip decision layer reads the predictor's output files from RESULTS.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- data locations ---------------------------------------------------------
# CASAS HH smart-home activity logs -- domain 2 (labeled hh*.csv files).
CASAS_DIR = Path(os.environ.get("APA_CASAS_DIR", ROOT / "data" / "raw" / "casas-hh" / "labeled"))
# AndroidControl GUI episodes -- domain 3 (train-*.parquet shards).
AC_DIR = Path(os.environ.get("APA_AC_DIR", ROOT / "data" / "raw" / "android-control" / "data"))

# --- output locations -------------------------------------------------------
RESULTS = ROOT / "results"   # also holds the FingerTip predictor outputs (see README)
FIGS = ROOT / "figs"

RESULTS.mkdir(exist_ok=True)
