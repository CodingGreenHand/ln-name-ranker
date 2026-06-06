from __future__ import annotations

from .round2_listwise_scorer import LISTWISE_INCOMPLETE_MESSAGE, get_round2_listwise_status_summary


def aggregate_name_round2_listwise() -> None:
    summary = get_round2_listwise_status_summary()
    if summary["remaining_batches"] > 0:
        print(LISTWISE_INCOMPLETE_MESSAGE)
        return

    print("Round2 listwise aggregation is not implemented yet.")
    print("Raw items are complete, but aggregate logic is intentionally deferred to a later phase.")
