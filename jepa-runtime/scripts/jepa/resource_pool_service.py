"""Inference operations shared by both resource entry points."""
import torch


@torch.inference_mode()
def pool_operation(model, request, temperature, mode, model_version):
    operation = request["operation"]
    candidates = request["candidates"]
    ids = [candidate["id"] for candidate in candidates]
    if any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid or duplicate candidate ID")
    if operation not in ("propose", "forecast"):
        raise ValueError("Unknown resource operation")
    limit = request.get("limit", 16)
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Invalid resource proposal limit")
    if operation == "forecast" and len(candidates) > 64:
        raise ValueError("Invalid forecast batch")
    eligible = [c for c in candidates if c["skill"] in ("harvest", "pickup")]
    if operation == "propose":
        # In forecast-only mode the policy head remains disabled.
        if mode == "prediction":
            return {"proposals":[]}
        supported = [c for c in candidates if c["skill"] in ("harvest", "pickup", "explore")]
        if not supported:
            return {"proposals":[]}
        z = model.encoder(torch.tensor(request["vector"]).float()[None]).expand(len(supported), -1)
        scores = model.policy(torch.cat([z, torch.tensor([c["feature"] for c in supported]).float()], -1)).flatten()
        ranked = sorted(zip(supported, scores.tolist()), key=lambda pair: -pair[1])[:limit]
        return {"proposals":[{"id":c["id"], "policyScore":score} for c, score in ranked]}
    results = {cid: {"id":cid, "supported":False, "reason":"outside-resource-acquisition-model",
                     "modelVersion":model_version} for cid in ids}
    if model.method == "bc":
        for candidate in eligible:
            results[candidate["id"]]["reason"] = "checkpoint-has-no-trained-predictor"
    elif eligible:
        z = model.encoder(torch.tensor(request["vector"]).float()[None]).expand(len(eligible), -1)
        out, _ = model.forecast(z, torch.tensor([c["feature"] for c in eligible]).float())
        p = (out[:, 0]/temperature).sigmoid().tolist()
        duration = (out[:, 1].sigmoid()*20).tolist()
        for candidate, probability, seconds in zip(eligible, p, duration):
            cid = candidate["id"]
            results[cid] = {"id":cid, "supported":True, "modelVersion":model_version,
                            "result":{"probability":probability, "durationSeconds":seconds}}
    return {"predictions":list(results.values())}
