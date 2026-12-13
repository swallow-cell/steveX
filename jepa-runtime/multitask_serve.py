"""Serve the published multitask checkpoint with caller-owned candidate IDs."""
import json
import sys

import torch

from multitask_model import COVERAGE_VERSION, RESIDUAL_VERSION, SharedJEPA, predict


def main():
    torch.set_num_threads(1)
    checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    coverage = sys.argv[2:] == ["--coverage"]
    expected = COVERAGE_VERSION if coverage else RESIDUAL_VERSION
    if checkpoint.get("schema") != expected:
        raise ValueError(f"Expected checkpoint schema {expected}")
    model = SharedJEPA(residual=True).eval()
    model.load_state_dict(checkpoint["model"])
    print(json.dumps({"ready": True, "schema": expected}), flush=True)
    with torch.inference_mode():
        for line in sys.stdin:
            try:
                request = json.loads(line)
                entries = request["candidates"]
                ids = {json.dumps(entry["action"], sort_keys=True): entry["id"] for entry in entries}
                if len(ids) != len(entries) or len(set(ids.values())) != len(entries):
                    raise ValueError("Duplicate action or candidate ID")
                request["candidates"] = [entry["action"] for entry in entries]
                results = predict(model, request, allow_coverage=coverage) if entries else {"predictions": []}
                reply = {"predictions": [
                    {"id": ids[json.dumps(row["action"], sort_keys=True)], "supported": True,
                     "result": {"score": row["score"], "latent": row["latent"]}}
                    for row in results["predictions"]
                ]}
            except (ValueError, TypeError, KeyError) as error:
                reply = {"error": str(error)}
            print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
