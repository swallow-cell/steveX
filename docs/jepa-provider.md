# 本地 JEPA provider

SteveX 的合成与橡木链资源分支通过同一个候选池决策。策略、目标依赖、信息获取和失败恢复各自提出动作，池对完整动作参数去重并按 8/4/2/2 保留名额，默认预算 16。冻结模型通过候选 ID 返回预测或显式的不支持原因。原生 Brain 沿用 SteveX 的任务预算、执行队列与取消机制。

## 运行

适用 Minecraft Java 1.21.11。安装 SteveX 的 Node.js 依赖后，在目标机器人的 `llm` 设置中选择 `"provider": "jepa"`。可以同时配置 `scope`（`auto`、`craft` 或 `resource`）、`candidateBudget`（默认 16）和 `timeoutMs`（建议 90000）。

Windows x64 离线发行包提供经过验证的便携 Python、EmbeddingGemma 编码器和缓存。解压后运行发行包内的 `Verify.cmd`。对于已克隆本分支的 SteveX，源码已经接入，直接将以下路径指向解压目录即可。

| Agent 配置字段 | 解压目录下的文件或目录 |
| --- | --- |
| `llm.python` | `payload/jepa-runtime/python/python.exe` |
| `llm.encoderPath` | `payload/jepa-runtime/encoder` |
| `llm.textCache` | `payload/jepa-runtime/cache` |

上述三个目录放在仓库的 `jepa-runtime/` 下时，也可直接使用默认路径。可分别设置 `STEVEX_JEPA_PYTHON` 和 `STEVEX_JEPA_ENCODER` 指定解释器及编码器。合成服务固定使用 `google/embeddinggemma-300m` 修订 `57c266a740f537b4dc058e1b0cda161fd15afa75`。运行环境对齐 Python 3.13、PyTorch 2.13.0 CPU 和 Transformers 5.17.0。

在 SteveX 任务面板使用持续执行。例如“只用背包材料，最终拥有木棍 stick 8 根”或“从周围找材料，最后制作1把木镐”。可通过 `llm.decisionLog` 把候选池、预测结果及命令反馈写入本地 JSONL。

## 代码与确认方式

- `src/llm/jepa_client.js` 接入原生任务入口。
- `jepa-runtime/scripts/jepa_shared/` 提供候选契约、去重、配额、预测对齐。
- `jepa-runtime/scripts/jepa_language/` 和 `jepa-runtime/scripts/jepa/` 提供合成与资源模型服务。
- `jepa-runtime/models/manifest.json` 保存两套检查点、目标组件和校准的哈希。

```sh
node --test test/brain.test.js test/task_session.test.js test/jepa_shared.test.js
```
