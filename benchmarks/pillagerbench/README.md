# Restore and run local JEPA

Clone the SteveX `jepa/pillager-mainline` branch, then run `npm ci` in its root. Install Java 21 and put it on PATH. Use a Python environment with CPU PyTorch and NumPy for JEPA. Set `STEVEX_JEPA_PYTHON` to that interpreter. The bundled checkpoints support local inference without API credentials.

## Prepare PillagerBench

The upstream checkout supplies the maps and Minecraft 1.19.4 server. Run these PowerShell commands from the SteveX root, with a fresh sibling directory for the benchmark.

```powershell
$checkout = (Get-Location).Path
git clone https://github.com/aialt/PillagerBench.git ../PillagerBench-local
git -C ../PillagerBench-local checkout --detach 4cc901351bde4f0cbb798ba4b9b6397b0fc2fa79
$patch = Join-Path $checkout 'benchmarks/pillagerbench/patches/local-jepa-1.19.4.patch'
git -C ../PillagerBench-local apply --ignore-space-change $patch
Push-Location ../PillagerBench-local
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt 'setuptools<81'
@'
openai_api_key = ""
deepseek_api_key = ""
openrouter_api_key = ""
'@ | Set-Content api_keys.py
Push-Location voyager/env/mineflayer
npm ci
Push-Location mineflayer-collectblock
../node_modules/.bin/tsc.cmd
Pop-Location
Pop-Location
Pop-Location
```

## Run a 120-second referee-scored smoke match

```powershell
node benchmarks/pillagerbench/tools/run-local-jepa.js --stage ../PillagerBench-local --output ../jepa-smoke --case 6 --episodes 1
```

Use cases 1–5 for Mushroom War and 6–10 for Dash & Dine. The default is five episodes per invocation. For one full scenario use all five cases with repeats 1–3, each with a distinct output directory. The default base seed is 20261204. Pass `--python` to override the PillagerBench interpreter. Use free ports for `--mc-port`, `--bridge-port` and `--web-port`. The referee bridge occupies four consecutive ports starting at `--bridge-port`.

Each output directory contains the generated match configuration, the Python harness log, per-episode referee results and per-agent JEPA decision logs.
