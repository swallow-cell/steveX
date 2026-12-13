"""Exercise both frozen services using only files from the offline release."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONUTF8"] = "1"


def serve(branch, model, operations, extra=()):
    command = [sys.executable, str(ROOT / "scripts" / branch / "serve.py"), str(ROOT / "models" / model), *extra]
    wire = "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in operations)
    process = subprocess.run(command, input=wire, cwd=ROOT, encoding="utf8", capture_output=True, timeout=240)
    if process.returncode:
        raise RuntimeError(process.stderr)
    ready, *results = [json.loads(line) for line in process.stdout.splitlines()]
    if not ready.get("ready") or len(results) != len(operations) or any("error" in r for r in results):
        raise RuntimeError(f"Unexpected {branch} response: {results}")
    return results


def main():
    import torch
    checkpoint = torch.load(ROOT / "models/language.pt", map_location="cpu", weights_only=True)
    items = [entry["name"] for entry in checkpoint["catalog"]["items"]]
    observed = {"instruction":"只用现有材料制作木棍 stick 8 根。", "inventory":[{"name":"oak_log", "count":1}],
                "initialInventory":[{"name":"oak_log", "count":1}], "workbench":True, "queries":[], "history":[]}
    _, craft = serve("jepa_language", "language.pt", [
        {"operation":"propose", "observationId":"bundle-smoke", "input":observed, "space":{"items":items,"recipes":[]}, "limit":16},
        {"operation":"forecast", "observationId":"bundle-smoke", "candidates":[
            {"id":"goal-query","action":{"skill":"recipes","item":"stick"}},
            {"id":"recovery-query","action":{"skill":"inventory"}},
            {"id":"terminal","action":{"skill":"DONE"}}], "inventoryItems":["stick"]}],
        ["--encoder-path",str(ROOT/"encoder"),"--cache",str(ROOT/"cache"),
         "--query-calibration",str(ROOT/"models/query-calibration.json")])
    assert [(p["id"],p["supported"]) for p in craft["predictions"]] == [
        ("goal-query",True),("recovery-query",True),("terminal",False)]
    harvest = {"id":"harvest","skill":"harvest","feature":[1,0,0]+[0]*11}
    explore = {"id":"explore","skill":"explore","feature":[0,0,1]+[0]*11}
    _, resource = serve("jepa", "resource.pt", [
        {"operation":"propose","vector":[0]*928,"candidates":[harvest,explore],"limit":16},
        {"operation":"forecast","vector":[0]*928,"candidates":[harvest,explore]}])
    assert [(p["id"],p["supported"]) for p in resource["predictions"]] == [("harvest",True),("explore",False)]
    print("OFFLINE PASS language propose/forecast, resource propose/forecast, ID alignment and support flags")


if __name__ == "__main__":
    main()
