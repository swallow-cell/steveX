"""Serve the frozen dense JEPA language checkpoint."""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import torch
from model import Features, LanguagePolicy
from text_encoder import TextEncoder

class QueryCalibration(NamedTuple):
    named: float
    ingredient: float
    unresolved_craft: float = 0.
    absent_named_item: float = 0.


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rss_bytes():
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss

def unresolved_craft(context):
    if context["inventory"] is None:
        return False
    inventory = {slot["name"] for slot in context["inventory"] if slot["count"] > 0}
    last_result = {event["item"]: event["ok"] for event in context["history"]
                   if event["skill"] == "craft" and event["item"]}
    return any(not ok and item not in inventory for item, ok in last_result.items())


def batch_inputs(feature, rows, language="normal", query_calibration=None):
    inputs = [row["before"] for row in rows]
    states = feature.state(inputs)
    texts = [row["instruction"] for row in inputs]
    if language == "empty":
        texts = [""] * len(texts)
    if language == "swap":
        texts = texts[1:] + texts[:1]
    states["catalog_mentions"] = feature.catalog_mentions(texts,inputs)
    if query_calibration:
        named, ingredient, pending, absent = QueryCalibration(*query_calibration)
        mentions = states["catalog_mentions"]
        if named:
            if mentions is None:
                raise ValueError("Named query calibration requires a localized item catalog")
            states["query_bias"] = named*(mentions[...,0]-mentions[...,1])
        if ingredient:
            bonus = ingredient*feature.missing_recipe_ingredients(inputs)
            states["query_bias"] = states.get("query_bias",0)+bonus
        if pending:
            states["done_penalty"] = states["counts"].new_tensor([pending * unresolved_craft(state) for state in inputs])
        if absent:
            if mentions is None:
                raise ValueError("Absent item calibration requires a localized item catalog")
            mentioned = mentions[..., 0].bool()
            single_absent = (mentioned.sum(-1) == 1) & (mentioned & (states["counts"] == 0)).any(-1) & states["known"]
            states["done_penalty"] = states.get("done_penalty", 0) + absent * single_absent
    return states, feature.encoder.padded(texts, feature.device)

def load_policy(args):
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    options = {**checkpoint["encoder"], "device": args.device}
    options["model_path"] = args.encoder_path or None
    encoder = TextEncoder(args.cache, **options)
    comparable = lambda identity: {key:value for key,value in identity.items() if key != "device_type"}
    if comparable(encoder.identity) != comparable(checkpoint["encoder_identity"]):
        raise ValueError("Checkpoint text encoding differs from inference text encoding")
    localized = checkpoint.get("localized_names",{})
    feature = Features(checkpoint["catalog"], encoder, args.device, localized)
    model = LanguagePolicy(encoder.width, len(feature.names), checkpoint["width"], bool(localized),
                           checkpoint.get("world_model", "dense")).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return checkpoint, model, feature

def load_query_calibration(args):
    if not args.query_calibration:
        return None
    settings = json.loads(Path(args.query_calibration).read_text(encoding="utf-8"))
    if settings["checkpointSha256"] != digest(Path(args.checkpoint).read_bytes()):
        raise ValueError("Query calibration does not match the checkpoint")
    selected = settings["selected"]
    weights = QueryCalibration(selected["named"], selected["ingredient"],
                               selected.get("unresolvedCraft", 0.), selected.get("absentNamedItem", 0.))
    if any(not 0 <= weight <= 8 for weight in weights):
        raise ValueError("Invalid query calibration weight")
    return weights

@torch.inference_mode()
def forecast_candidates(model, feature, mode, state, latent, space, candidates, inventory_items):
    if not isinstance(candidates, list) or len(candidates) > 64:
        raise ValueError("Invalid forecast batch")
    if inventory_items is None:
        inventory_items = feature.names
    if not isinstance(inventory_items, list) or len(set(inventory_items)) != len(inventory_items) or any(
            item not in feature.ids for item in inventory_items):
        raise ValueError("Invalid inventory forecast columns")
    recipes = {(r["item"], r["recipeId"], r["version"]): r for r in space["recipes"]}
    results, supported = {}, []
    for candidate in candidates:
        cid, action = candidate["id"], candidate["action"]
        if not isinstance(cid, str) or not cid or cid in results:
            raise ValueError("Invalid or duplicate candidate ID")
        reason = None
        skill = action["skill"]
        if mode != "jepa":
            reason = "checkpoint-has-no-trained-predictor"
        elif skill in ("DONE", "BLOCKED"):
            reason = "terminal-action"
        elif skill == "craft":
            recipe = recipes.get((action.get("item"), action.get("recipeId"), action.get("version")))
            if not recipe or action.get("station") not in recipe["stations"] or not (
                    type(action.get("repetitions")) is int and 1 <= action["repetitions"] <= recipe["max"]):
                reason = "craft-outside-current-action-space"
        elif skill not in ("inventory", "recipes") or (skill == "recipes" and action.get("item") not in feature.ids):
            reason = "unsupported-action"
        results[cid] = {"id":cid, "supported":reason is None}
        if reason:
            results[cid]["reason"] = reason
        else:
            supported.append(candidate)
    if supported:
        forecast = model.forecast_many(latent, [c["action"] for c in supported], feature, state, [0]*len(supported))
        # Inventory readout uses checkpoint item order and trained log1p units.
        inventory = model.readout(forecast)[:, [feature.ids[item]-1 for item in inventory_items]].cpu().numpy().astype("<f4", copy=False)
        vectors = forecast.cpu().numpy().astype("<f4", copy=False)
        known = model.known_readout(forecast).sigmoid().flatten().tolist()
        for candidate, vector, counts, probability in zip(supported, vectors, inventory, known):
            results[candidate["id"]]["result"] = {
                "latentF32LE":base64.b64encode(vector).decode("ascii"),
                "inventoryLog1pF32LE":base64.b64encode(counts).decode("ascii"),
                "inventoryKnownProbability":probability,
            }
    return {"predictions":list(results.values()), "inventoryItems":inventory_items}


def serve(args):
    checkpoint, model, feature = load_policy(args)
    encoder = feature.encoder
    calibration = load_query_calibration(args)
    print(json.dumps({"ready":True,"mode":checkpoint["mode"],"encoder":encoder.identity}), flush=True)
    context = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            operation = request.get("operation", "legacy")
            if operation == "forecast":
                if context is None or request["observationId"] != context[0]:
                    raise ValueError("Forecast observation differs from the current proposal")
                _, state, latent, space = context
                reply = forecast_candidates(model, feature, checkpoint["mode"], state, latent, space, request["candidates"],
                                            request.get("inventoryItems"))
                print(json.dumps(reply, separators=(",", ":"), allow_nan=False), flush=True)
                continue
            if operation not in ("legacy", "propose"):
                raise ValueError("Unknown policy operation")
            limit = request.get("limit", 4)
            if type(limit) is not int or not 1 <= limit <= 64:
                raise ValueError("Candidate limit must be an integer in [1, 64]")
            if request["space"]["items"] != feature.names:
                raise ValueError("Runtime item registry differs from checkpoint")
            start = time.perf_counter()
            previous_ms = encoder.encode_ms
            state, (text, mask) = batch_inputs(feature, [{"before":request["input"]}],query_calibration=calibration)
            legal = [request["space"]["recipes"]]
            with torch.inference_mode():
                latent, conditioned = model.policy(state, text, mask)
                items = model.item_distributions(conditioned,state,feature.items)
                dist = model.distributions(conditioned, state, items, legal, 0)
                candidates = model.candidates(dist, feature, legal[0], limit)
                if operation == "propose":
                    context = (request["observationId"], state, latent, request["space"])
                reference = model.candidates(dist, feature, legal[0], 4) if operation == "propose" else None
            reply = {"candidates":[{"action":action,"score":score} for action,score in candidates],
                     "metrics":{"encoderMs":encoder.encode_ms-previous_ms, "policyMs":(time.perf_counter()-start)*1000,
                                "processRssBytes":rss_bytes(),
                                "cudaPeakBytes":torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None}}
            if reference is not None:
                reply["reference"] = [{"action":action,"score":score} for action,score in reference]
        except (ValueError, KeyError, RuntimeError, TypeError) as error:
            reply = {"error":str(error)}
        print(json.dumps(reply), flush=True)

if __name__ == "__main__":
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--query-calibration", required=True)
    parser.add_argument("--encoder-path")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    serve(parser.parse_args())
