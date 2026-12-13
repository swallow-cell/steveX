"""Smoke-test the VL-JEPA skeleton (no weights required)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory() as folder:
        frame = Path(folder) / "frame.png"
        frame.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        payload = [
            {"domain": "craft", "instruction": "制作一个工作台",
             "state": {"item:oak_planks": 4, "x": 0, "y": 64, "z": 0},
             "candidates": [
                 {"id": "a", "action": {"command": "craft", "item": "crafting_table"}},
                 {"id": "b", "action": {"command": "craft", "item": "stick"}}]},
            {"domain": "craft", "instruction": "做木棍",
             "state": {"item:oak_planks": 2},
             "candidates": [
                 {"id": "c", "action": {"command": "craft", "item": "stick"}}]},
            {"domain": "craft", "instruction": "看图合成工作台",
             "state": {"item:oak_planks": 4},
             "frames": [str(frame)],
             "candidates": [
                 {"id": "f", "action": {"command": "craft", "item": "crafting_table"}}]},
        ]
        wire = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in payload)
        process = subprocess.run([sys.executable, str(ROOT / "inference.py")], input=wire,
                                 cwd=ROOT, encoding="utf8", capture_output=True, timeout=120)
    if process.returncode:
        raise RuntimeError(process.stderr)
    ready, *results = [json.loads(line) for line in process.stdout.splitlines()]
    assert ready.get("ready") is True, ready
    assert ready.get("schema") == "vljepa-smoke", ready
    assert len(results) == len(payload), results
    for request, result in zip(payload, results):
        assert "error" not in result, result
        assert len(result["predictions"]) == len(request["candidates"]), result
        for row in result["predictions"]:
            assert row["supported"] is True
            assert isinstance(row["result"]["score"], float)
            assert len(row["result"]["latent"]) == 96
    print("VLJEPA SMOKE PASS:", ready["schema"],
          "| scores:", [[round(p["result"]["score"], 4) for p in r["predictions"]] for r in results])


if __name__ == "__main__":
    main()
