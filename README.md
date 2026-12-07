# steveX
一个基于 Mineflayer 的 Minecraft LLM Agent 框架，支持多 Agent 管理、79 个命令、Web 面板实时监控。

> 运行时采用 Mineflayer，已加入 Brain 生命周期与动作仲裁修复，以及可选的后台共享 Fabric 观测端。[运行说明与验收记录](docs/integration-runtime-render.md)。

> 已迁入按 agent 隔离的 NBT 查询与可选记忆复原调试，不引入 DSH。[NBT API 与调试指南](docs/nbt-memory-debug.md)。

> 分支收拢采用保留历史的合并，旧研究路线通过归档标签保留。[分支与历史说明](docs/branch-consolidation.md)。

> **项目定位：** 构建一套 **以"版本控制"与"群体进化"为核心的多智能体系统架构**，在 Minecraft 虚拟环境中探索 AI Agent 的前沿技术。

![design](./docs/images/design.png)

---

## 快速开始

### 1. 安装依赖

```bash
npm install
```

### 2. 配置

编辑 `configs/defaults/app.json`

### 3. 启动

```bash
npm start
```

---

## JEPA Multitask v2

从 [Pilot v2 Release](https://github.com/swallow-cell/steveX/releases/tag/jepa-multitask-pilot-v2) 下载 [SteveX 适配器 ZIP](https://github.com/swallow-cell/steveX/releases/download/jepa-multitask-pilot-v2/steveX-JEPA-v2-team-adapters.zip)，解压覆盖到 SteveX 仓库根目录。运行环境需要 Minecraft Java 1.21.11、Node.js 22.18 或更新版本，以及安装了 CPU 版 PyTorch 的 Python。可通过 `STEVEX_JEPA_PYTHON` 指定 Python 路径。

按需把权重放到 `jepa-runtime/models/`：

| 文件 | 用途 | 获取方式 |
| --- | --- | --- |
| `multitask-shared-v2.pt` | 合成和蓝图放置候选排序 | [Release 下载](https://github.com/swallow-cell/steveX/releases/download/jepa-multitask-pilot-v2/multitask-shared-v2.pt) |
| `multitask-coverage-v2.pt` | 熔炼、逃脱、双机交接和长任务的候选与阶段决策 | 单独分发，扩域和团队模式需要此文件 |

基础 v2 只需第一份权重。修改示例配置中的 Minecraft 地址、端口和用户名，然后在 PowerShell 中启动：

```powershell
$env:STEVEX_CONFIG = 'configs/examples/jepa-multitask-v2.json'
npm start
```

- **扩域模式**：将配置路径改为 `configs/examples/jepa-multitask-v2-coverage.json`，使用两份权重和统一候选池。
- **团队模式**：使用 `configs/examples/jepa-team-coordinator.json` 并设置 `DEEPSEEK_API_KEY`。DeepSeek 负责分工和重规划，各机器人独立用 JEPA 验证并执行任务。通过 `POST /api/team/tasks` 提交任务。

示例指令、候选池模式和团队任务 API 见适配器 ZIP 内的 `jepa-runtime/MULTITASK-V2.md`。

---

## 功能特性

### 命令系统（79 个命令）

- **Actions（58 个）** — 动作指令：移动、挖掘、建造、交互、合成等
- **Queries（15 个）** — 环境查询：位置、血量、背包、附近方块/实体等
- **Creative（6 个）** — 创造模式：飞行、物品栏编辑等

所有命令自动加载，详见 [`src/commands/`](src/commands/)。

特殊工作站、村民交易及当前窗口查询见 [Mineflayer 工作站 API](docs/mineflayer-workstations.md)。

逐项人工验收见 [API 分类清单、调用参数与测试状态](docs/api-acceptance-checklist.md)。
采集、工作台合成与六面放置的成功判定及 Benchmark 用法见 [动作结果契约](docs/gather-build-contract.md)。
共享命令目录见 [自动生成的分类目录](docs/command-catalog.md)。分类源为 `src/commands/catalog.js`，参数和说明来自命令定义；修改后运行 `npm run docs:commands`，用 `npm run docs:commands -- --check` 检查同步。

### 多 Agent 管理

支持同时管理多个 Minecraft 机器人，每个 Agent 独立配置 Minecraft 连接和 LLM 参数。

### Web 面板

打开 http://localhost:8090 查看状态、启停 Agent、发送聊天命令和查看实时日志。

---

## 研究探索

原 Fabric GPU 视觉采集与 MemoryWorld 原型通过
[`archive/research-visual-world-model-2026-10-21`](https://github.com/piggy4/steveX/tree/archive/research-visual-world-model-2026-10-21)
标签保留。当前主线由 Mineflayer 执行玩家动作，可选共享 Fabric 渲染与独立记忆复原调试；不引入旧 DSH 运行时。
迁移内容和未完成项见 [迁移核查](docs/research-migration-parity.md)，同学接手见 [Fabric 交接文档](docs/fabric-handover.md)。

项目贡献者见 [`CONTRIBUTORS.md`](CONTRIBUTORS.md)。

---

## 多 Agent 配置示例

```json
{
  "agents": [
    {
      "name": "steveX-1",
      "minecraft": {
        "host": "localhost",
        "port": 25565,
        "username": "steveX-1",
        "auth": "offline",
        "version": false
      },
      "llm": {
        "provider": "deepseek",
        "apiKey": "YOUR_KEY_1",
        "model": "deepseek-v4-flash",
        "baseUrl": "https://api.deepseek.com/v1/chat/completions",
        "timeoutMs": 20000
      }
    },
    {
      "name": "steveX-2",
      "minecraft": {
        "host": "localhost",
        "port": 25565,
        "username": "steveX-2",
        "auth": "offline",
        "version": false
      },
      "llm": {
        "provider": "deepseek",
        "apiKey": "YOUR_KEY_2",
        "model": "deepseek-v4-flash",
        "baseUrl": "https://api.deepseek.com/v1/chat/completions",
        "timeoutMs": 20000
      }
    }
  ]
}
```


## 技术栈

| 技术 | 用途 |
|------|------|
| Node.js ≥22.18.0 | 运行时，直接加载现有 TypeScript 模块 |
| CommonJS | 模块系统 |
| mineflayer ^4.39.0 | Minecraft 机器人库 |
| mineflayer-pathfinder ^2.4.5 | 寻路插件 |
| Express ^5.2.1 | Web 框架 |
| ws ^8.20.1 | WebSocket 实时推送 |
| DeepSeek API | LLM 调用 |
