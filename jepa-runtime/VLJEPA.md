# VL-JEPA System1 接入

把原有 JEPA 打分器换成 VL-JEPA 主体的第一步。当前是**可运行骨架**：接口、token 序列、候选打分链路都已打通，真权重加载是一个明确的接缝。

## 启用

把 agent 的 `llm` 改成：

```json
{"provider":"jepa","backend":"vljepa"}
```

或直接用 `configs/examples/jepa-vljepa.json`。Python 路径同 JEPA：`STEVEX_JEPA_PYTHON`。

## 目录

```
jepa-runtime/
├── vljepa/
│   ├── backbone.py        X-Encoder / Predictor / Y-Encoder 接口（无权重时哈希降级）
│   ├── state_encoder.py   inventory/position/health/history -> token 序列
│   ├── model.py           VLJEPASystem1.encode / score
│   └── heads/score_head.py
├── inference.py           stdin/stdout JSON-lines 服务
├── verify_vljepa.py       Python smoke test
└── verify_vljepa_node.js  Node -> Worker -> inference.py 端到端测试
```

## 请求契约

与 `multitask_serve.py` 相同，额外可选 `frames`：

```json
{"domain":"craft","instruction":"制作一个工作台","state":{"item:oak_planks":4},
 "candidates":[{"id":"a","action":{"command":"craft","item":"crafting_table"}}],
 "frames":["path/to/frame.png"]}
```

回复：

```json
{"predictions":[{"id":"a","supported":true,"result":{"score":0.12,"latent":[...]}}]}
```

`frames` 缺省时视觉塔不贡献 token。

## 模式

- `vljepa-smoke`：无权重，哈希编码。**分数是占位值，没有语义**，只验证链路。
- `vljepa`：权重加载成功后切换。

ready 行会打印当前模式：`{"ready":true,"schema":"vljepa-smoke"}`。

## 接权重

1. 运行下载脚本（需要 ~3.5GB 空闲磁盘）：

   ```powershell
   cd jepa-runtime
   python download_weights.py               # open-vljepa.pt (~2.1GB) + 本地 embeddinggemma
   python download_weights.py --include-vjepa2   # 再加 V-JEPA2 ViT-L (~1.3GB)
   ```

   产出：

   ```
   weights/
     open-vljepa.pt      cun-bjy/open-vljepa best.pt
     vjepa2/             facebook/vjepa2-vitl-fpc64-256
     embeddinggemma/     runs/jepa-language/embeddinggemma-http 的副本
   ```

2. `inference.py` 检测到 `vjepa2/` + `embeddinggemma/` 后自动切 1536 维（`weights_available()`），并调用 `VLJEPABackbone.load()`。
3. **predictor 适配器已实现**：[`vljepa/adapter.py`](adapter.py) 的 `load_predictor()` 会把 `best.pt` 的 `predictor.*` 张量加载进 [`vljepa/predictor.py`](predictor.py) 的 `Predictor`（Llama 后 8 层 + vis_proj + out_proj，双向注意力，按 LlamaConfig 构建，不需要 gated 的 Llama 仓库）。key 完全匹配，不匹配会抛错而不是静默半加载。
4. 视觉塔的帧预处理（V-JEPA2 的 256² tubelet）还没接，`encode_frames` 仍走哈希；这是下一步。

## 验证

```powershell
cd jepa-runtime
python verify_adapter.py     # predictor 适配器（合成权重，无需下载）
python verify_vljepa.py      # 服务契约 smoke
node verify_vljepa_node.js   # Node -> inference.py 端到端
```
