# Local JEPA for PillagerBench

This integration uses SteveX's command executor and its locked Mineflayer dependencies. PillagerBench's Mushroom War and Dash & Dine scenarios use the offline `multitask-v2-coverage` backend. The adapter ranks candidates with the bundled `multitask-shared-v2.pt` and `multitask-coverage-v2.pt` checkpoints.

Install the Node dependencies with `npm ci`. Install CPU PyTorch and NumPy in a Python environment, then set `STEVEX_JEPA_PYTHON` to that interpreter if it differs from `python` on the path.

Set `STEVEX_PILLAGER_PROVIDER=jepa` and point `STEVEX_PILLAGER_ROOT` to this checkout before starting the PillagerBench SteveX team controller with the benchmark harness. Use Minecraft Java 1.19.4 for these two scenarios. The local backend takes no API credentials. Its per-agent decision logs are written to the trial output directory.

The adapter uses the mainline `collect item <name>`, `goto`, and assisted `drop <item> <count> to <player>` commands. Follow the [PillagerBench restore guide](../benchmarks/pillagerbench/README.md) to prepare the upstream maps and run a local JEPA match.
