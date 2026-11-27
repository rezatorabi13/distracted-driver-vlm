"""Paths, label space and run settings shared by all modules."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = ROOT / ".cache"

SEED = 42
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MIN_SECONDS_BETWEEN_CALLS = float(os.getenv("MIN_SECONDS_BETWEEN_CALLS", "4"))

# State Farm folder code -> activity label used in prompts and schemas
CLASSES = {
    "c0": "safe_driving",
    "c1": "texting_right",
    "c2": "phone_right",
    "c3": "texting_left",
    "c4": "phone_left",
    "c5": "operating_radio",
    "c6": "drinking",
    "c7": "reaching_behind",
    "c8": "hair_and_makeup",
    "c9": "talking_to_passenger",
}
SAFE = "safe_driving"

# Operational taxonomy: what a fleet acts on. Hand laterality carries no risk information,
# and handheld phone use is the behaviour regulators and insurers single out.
RISK_GROUP = {a: ("safe" if a == SAFE else "phone_use" if a.startswith(("texting", "phone")) else
                  "other_distraction") for a in CLASSES.values()}
