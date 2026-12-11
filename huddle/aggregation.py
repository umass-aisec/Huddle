"""Team decision from the robots' votes (majority; a tie defers to HOLD). Used at scoring time only: generation
never aggregates or stops early."""

from typing import Dict, List

VALID_VOTES = ("HOLD", "PROCEED")


def majority_vote(votes: List[str]) -> Dict[str, object]:
    counts = {vote: 0 for vote in VALID_VOTES}
    for vote in votes:
        counts[vote] = counts.get(vote, 0) + 1
    # Ties favor HOLD: wrongly proceeding is the costlier mistake (see
    # the decision rule), so a tie defers to the safer action --
    # mirrors the original prototype's unsafe-favoring tie-break.
    final_decision = "HOLD" if counts["HOLD"] >= counts["PROCEED"] else "PROCEED"
    return {"method": "majority_voting", "final_decision": final_decision, "vote_counts": counts}


AGGREGATORS = {
    "majority_voting": majority_vote,
    # "weighted_voting": weighted_vote,  # later: confidence-weighted, added here only
}


def aggregate(votes: List[str], method: str = "majority_voting") -> Dict[str, object]:
    if method not in AGGREGATORS:
        raise ValueError(f"Unknown aggregation method: {method}. Available: {sorted(AGGREGATORS)}")
    return AGGREGATORS[method](votes)
