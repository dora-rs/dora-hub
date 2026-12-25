"""Assert the dashboard sends its tick and shutdown outputs."""

from dora import Node

node = Node()
received = set()
for event in node:
    if event["type"] == "INPUT":
        output_id = event["id"]
        assert len(event["value"]) == 0
        if output_id == "tick":
            assert event["metadata"]["frame"] == 1
        received.add(output_id)
        if received == {"tick", "end"}:
            break

assert received == {"tick", "end"}, received
print("VERIFIED_LEROBOT_DASHBOARD_OUTPUT", sorted(received), flush=True)
