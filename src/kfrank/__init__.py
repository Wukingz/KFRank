"""KFRank: source-calibrated fuzzy decision and ranking."""

from .evidence import KFRank, primary_fuzzy_risk, rule_contributions

__all__ = ["KFRank", "primary_fuzzy_risk", "rule_contributions"]
__version__ = "2.0.0.dev0"
