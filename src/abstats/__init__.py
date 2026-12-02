"""abstats: design, monitor and analyze online controlled experiments."""

from .checks import SRMResult, Verdict, classify, srm_test
from .cuped import CupedResult, cuped
from .design import mde, power, sample_size, sample_size_proportion
from .lift import LiftResult, compare, compare_from_stats
from .sequential import (
    SequentialDecision,
    boundaries,
    crossing_probabilities,
    inflation_factor,
    obrien_fleming_spending,
    pocock_spending,
    sequential_test,
)

__version__ = "0.1.0"

__all__ = [
    "CupedResult",
    "LiftResult",
    "SRMResult",
    "SequentialDecision",
    "Verdict",
    "boundaries",
    "classify",
    "compare",
    "compare_from_stats",
    "crossing_probabilities",
    "cuped",
    "inflation_factor",
    "mde",
    "obrien_fleming_spending",
    "pocock_spending",
    "power",
    "sample_size",
    "sample_size_proportion",
    "sequential_test",
    "srm_test",
]
