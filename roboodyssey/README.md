# 核心库 `roboodyssey`

本目录只包含环境、交互、评测、Oracle 接口，以及直接服务于这些能力的数据读取、证据和报告代码。核心库不导入 Agent Integrations 或 DataSynth。

## 模块

| 模块 | 职责 |
|---|---|
| `data/`、`scenes/dataset_loader.py` | 独立 Scene／Session 目录或 tar、现有发布包、资源校验 |
| `scenes/`、`runtime/environment.py` | Isaac 仿真环境、状态、观测和可注入传感器桥接 |
| `interaction/`、`runtime/` | 通用 JSONL 协议、Agent 子进程、连续 Session 请求循环与证据记录 |
| `evaluation/` | 成功判定、数值评分和私有评分参考 |
| `artifacts/`、`reporting/` | 结果布局、哈希、离线诊断与报告 |
| `launch/`、`cli.py`、`run.py` | 通用启动、序列隔离和命令包装 |

公共入口为 `load_scene(source)`、`load_session(source)` 和 `BenchmarkSuite(scene, sessions)`；`source` 是目录或 tar 包。`BenchmarkSuite.interact` 接受通用 Agent 对象和环境工厂，`evaluate` 汇总已记录的证据。已有发布包通过 `load_published_dataset` 读取。

Builder／DataSynth 使用 `archives/scenes/*.tar` 和 `archives/sequences/*.tar` 交付冻结输入，使用 `load_scene`／`load_sequence` 读取。
序列归档自动绑定共享场景归档，临时展开随读取生命周期清理；归档和审查索引由 `artifacts/archive.py` 提供。Benchmark 输出契约保持原样。

具体资源格式和 Python 示例见 [独立输入指南](../docs/SCENE_SESSION.md)，完整调用链见 [架构说明](../docs/ARCHITECTURE.md)。

新参考导航使用带来源和初始几何的 PhysX 逐物体占用；准备和运行时共用采样与读取规则。
证据缺失或失效时明确拒绝建图，详见 [参考占用契约](../docs/PUBLIC_API.md#physx-reference-occupancy)。

For optional fixed-step in-process synthesis see [the observation protocol](../docs/PROTOCOL.md#opt-in-kinematic-synthesis).
