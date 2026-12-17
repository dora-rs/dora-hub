"""Consume O-38 intentions and report effective planner actions."""

import json
import os
from collections import Counter
from pathlib import Path

from dora_intent_recognition.contract import validate_metadata
from dora_intent_recognition.schema import arrow_to_intent


def main() -> None:
    """Validate each header and summarize the finite mocap scenario."""
    from dora import Node

    records = []
    actions = Counter()
    validities = Counter()
    for event in Node():
        if event["type"] in ("STOP", "INPUT_CLOSED"):
            break
        if event["type"] != "INPUT" or event["id"] != "intent":
            continue
        metadata = event["metadata"]
        valid, errors = validate_metadata(metadata)
        if not valid:
            raise ValueError("Invalid intent metadata: " + ", ".join(errors))
        prediction = arrow_to_intent(event["value"])
        validity = metadata["validity"]
        effective_action = (
            "pause"
            if validity in ("low_confidence", "stale", "unpaired", "rejected")
            else prediction.planner_action
        )
        actions[effective_action] += 1
        validities[validity] += 1
        records.append(
            {
                "metadata": metadata,
                "intent": prediction.intent_class,
                "intent_class": prediction.intent_class,
                "scores": list(prediction.scores),
                "window_start_ns": prediction.window_start_ns,
                "confidence": prediction.confidence,
                "planner_action": prediction.planner_action,
                "effective_action": effective_action,
            }
        )
        print(
            f"[planner] #{metadata['header_seq']} {prediction.intent_class} "
            f"validity={validity} action={effective_action} "
            f"scores={list(prediction.scores)} "
            f"window_start_ns={prediction.window_start_ns}",
            flush=True,
        )
    summary = {
        "frames": len(records),
        "metadata_all_valid": True,
        "validity_counts": dict(validities),
        "effective_action_counts": dict(actions),
    }
    print("[planner] summary " + json.dumps(summary), flush=True)
    if output := os.environ.get("O38_EXAMPLE_RECORD"):
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({**summary, "records": records}, indent=2, default=str) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
