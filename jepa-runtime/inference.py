"""Serve the VL-JEPA candidate contract over stdin/stdout JSON lines.

Request::

    {"domain","instruction","state","candidates":[{"id","action"}],"frames":[paths]}

Reply::

    {"predictions":[{"id","supported":true,"result":{"score","latent"}}]}

``frames`` is optional; when omitted the visual tower contributes no tokens.
"""
import json
import sys

import torch

from vljepa.backbone import EMBEDDING_WIDTH, SMALL_WIDTH, weights_available
from vljepa.model import VLJEPASystem1


def main():
    torch.set_num_threads(1)
    width = EMBEDDING_WIDTH if weights_available() else SMALL_WIDTH
    model = VLJEPASystem1(width=width, device="cpu")
    model.backbone.load()
    print(json.dumps({"ready": True, "schema": f"vljepa-{model.backbone.mode}"}), flush=True)
    with torch.inference_mode():
        for raw in sys.stdin.buffer:
            try:
                request = json.loads(raw.decode("utf-8"))
                entries = request.get("candidates") or []
                ids = [entry["id"] for entry in entries]
                if len(ids) != len(set(ids)):
                    raise ValueError("Duplicate candidate ID")
                rows = model.score(request["state"], request.get("instruction", ""),
                                   [entry["action"] for entry in entries], request.get("frames"))
                reply = {"predictions": [{"id": candidate_id, "supported": True, "result": row}
                                         for candidate_id, row in zip(ids, rows)]}
            except (ValueError, TypeError, KeyError) as error:
                reply = {"error": str(error)}
            print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
