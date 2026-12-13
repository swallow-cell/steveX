# SteveX JEPA Multitask v2

将覆盖包解压到 SteveX 项目根目录。包内自带 `multitask-shared-v2.pt`，需要 SteveX 的 Node.js 依赖和安装了 CPU 版 PyTorch 的 Python。可用 `STEVEX_JEPA_PYTHON` 指向该 Python 可执行文件。

在已有配置中，将机器人的整个 `llm` 对象替换为：

```json
{"provider":"jepa","backend":"multitask-v2"}
```

也可修改示例配置中的 Minecraft 地址和端口，从 SteveX 根目录启动：

```powershell
$env:STEVEX_CONFIG = 'configs/examples/jepa-multitask-v2.json'
npm start
```

使用 Minecraft Java 1.21.11。推理离线运行，无需 DeepSeek API key 或 EmbeddingGemma。合成使用目标依赖、配方查询和 v2 候选排序。橡木链采集沿用现有资源规则，日志标明 v2 不支持该领域的预测。

显式蓝图使用背包材料与就地可达支撑面。指令示例：

```text
蓝图 [{"item":"stone","position":[202,100,200]},{"item":"stone","position":[203,100,200]}]
```

坐标是世界绝对坐标，支持最多 40 个无状态变体的实心方块。

熔炼支持显式炉子坐标、原料、煤炭或木炭与数量。目标的数量指本次新增成品，位置可使用已有空炉或背包里的熔炉：

```text
熔炼 {"position":[302,100,300],"input":"beef","fuel":"coal","count":1}
```

规则工作流会核对炉窗和槽位，并等待实际产物再取出。决策日志把熔炉和房间逃脱归为规则执行，预测标为不支持。训练目录中的资源实验检查点仅用于验证，与本包中冻结的 v2 权重分别保存。

## 启用扩域候选池

扩域覆盖包包含两个冻结检查点。原 v2 继续为已有合成和蓝图打分，扩域权重负责熔炼、逃脱、交接和阶段任务。机器人的配置可以替换为：

```json
{"provider":"jepa","backend":"multitask-v2-coverage","coverageMode":"pool","candidateBudget":16}
```

`coverageMode` 可设为 `legacy`、`shadow` 或 `pool`。前者按适配器的候选顺序选择，中间模式预测完整候选池并记录影子选择，最后一种允许模型在同优先级的可执行候选间排序。单一合法动作仍由前置条件决定。可以设置 `decisionLog` 保存候选、预测、拒绝原因和执行反馈。多个槽位或移动参数对应不同候选 ID；当扩域模型只能分辨到技能层级时，这些候选共用该技能的预测。

### 结构化任务

熔炼沿用前面的指令。材料不足时会考虑五格内已观察到的同类掉落物。炉位被占用时会尝试换到能放置的站位。

```text
逃脱 {"door":[498,100,500],"direction":"west"}
```

逃脱需要指定橡木门的下半格和出口方向。运行时会检查出口地面与头部空间，并用真实位置验收。

交接需要两个机器人收到相同的交接 ID、物品、数量与箱子坐标。每次使用新的 ID，使用双方都够得到的空单箱。以下两条分别给发送方和接收方：

```text
交接 {"id":"job-01","role":"send","peer":"Receiver","item":"cobblestone","count":2,"chest":[812,100,810]}
交接 {"id":"job-01","role":"receive","peer":"Sender","item":"cobblestone","count":2,"chest":[812,100,810]}
```

阶段任务使用显式的橡木采集、熔炼、合成、放置四段目标。放置完毕后，用世界方块验收。工作台、燃料与配方要求的额外材料由场景或背包提供：

```text
阶段任务 {"gather":1,"smelt":{"position":[912,100,910],"input":"oak_log","fuel":"coal","count":1},"craft":{"item":"torch","repetitions":1,"quantity":4,"station":"hand"},"build":[{"item":"torch","position":[912,100,911]}]}
```

## DeepSeek 指导多个 JEPA

使用 `configs/examples/jepa-team-coordinator.json`，按实际世界修改机器人的地址和用户名。设置 `DEEPSEEK_API_KEY` 后照常启动 SteveX。每个机器人拥有独立的任务、观察和执行器，可以为它分别配置 `llm.checkpoint` 和 `llm.coverageCheckpoint`，检查点需符合相应模型的 schema。示例使用包内两份冻结权重。

向本机面板的 `POST /api/team/tasks` 提交任务：

```json
{"agents":["builder","supplier"],"goal":"先由 supplier 在空单箱 [812,100,810] 给 builder 交接 2 个 cobblestone。交接完成后，由 builder 按坐标 [813,100,811] 放置一个 cobblestone。"}
```

用 `GET /api/team/tasks/<id>` 查看阶段与验收状态，用 `DELETE /api/team/tasks/<id>` 请求取消。总目标和结构化阶段由整个团队共享。DeepSeek 每次只接收目标、参与者的位置和库存、已执行阶段及状态。计划通过本地技能契约检查后才下发，游戏命令由对应机器人的 JEPA 适配器发出。

当前支持有明确实体或坐标的建造、熔炼、逃脱、配对交接及显式阶段任务。单机器人阶段阻塞时，协调层可用新观察最多重新规划两次，保留已验收阶段。交接中途失败时停止团队，等待确认箱子和双方库存。计划完成表示已下发阶段通过本地验收，开放式语言目标的完整性取决于计划覆盖。在线调整改变任务安排，权重保持冻结。
