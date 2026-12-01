# RoboOdyssey｜万境长行

Builder 与 DataSynth 的批量归档目录见 [归档目录约定](docs/ARCHIVE_CONTRACT.md)。Benchmark 沿用现有输出契约。

RoboOdyssey 是面向长期具身任务的仿真交互与评测框架。核心库负责加载场景和任务、运行环境、记录交互证据并评分；被评 Agent 与数据合成代码分别位于独立仓库。当前仿真后端使用 Isaac Sim，支持导航、搬运和问答任务。

## 从哪里开始

| 需求 | 文档 |
|---|---|
| 了解模块和调用关系 | [架构说明](docs/ARCHITECTURE.md)、[核心库](roboodyssey/README.md) |
| 加载 Scene／Session 目录或 tar | [独立输入指南](docs/SCENE_SESSION.md) |
| 使用已有发布数据包运行评测 | [运行指南](docs/LAUNCH.md)、[数据格式](docs/DATA_FORMAT.md) |
| 接入被评 Agent | [Agent Integrations](https://github.com/Qingyan-QLab/RoboOdyssey-Agent-Integrations)、[协议](docs/PROTOCOL.md) |
| 准备场景、生成冻结任务 | [SessionBuilder](https://github.com/Qingyan-QLab/RoboOdyssey-SessionBuilder) |
| 执行序列、合成训练数据 | [DataSynth](https://github.com/Qingyan-QLab/RoboOdyssey-DataSynth) |
| 使用公共执行、采集及数据接口 | [公共 API](docs/PUBLIC_API.md)、[批次与比较](docs/BATCH.md) |
| 了解默认 Stretch3 本体与边界 | [机器人说明](docs/ROBOTS.md)、[运动说明](docs/MOTION.md) |
| 查看指标与结果 | [评分规则](docs/RULES.md)、[输出说明](docs/OUTPUTS.md) |
| 按改造计划继续工作 | [11.23 框架改进说明](11.23重要框架改进说明.md) |

## 快速使用

使用 Python 3.10+。主机环境可运行数据校验、CPU 测试和结果分析；实际仿真另需 Isaac Sim。模型及权重由各 Agent 集成单独提供。

```bash
./scripts/bootstrap.sh
python3 -m roboodyssey --help
python3 -m roboodyssey validate /path/to/session.tar
python3 -m roboodyssey run --dataset /path/to/session.tar --sequence seq_0001 --dry-run
```

独立 Scene 与 Session 均以**目录或 tar 包**传入，包内 manifest 列出 3D 文件和其他资源：

```bash
python3 -m roboodyssey run \
  --scene-source /path/to/scene_bundle \
  --session-source /path/to/session_bundle.tar \
  --dry-run
```

实际运行可通过 `--agent-cmd` 指定 Agent，并使用 Isaac Sim 的 Python 启动；参数、输入格式和示例见[独立输入指南](docs/SCENE_SESSION.md)。运行结果写入独立的 `results/` 子目录。

核心提供 Builder／DataSynth 使用的归档读写与校验能力：Builder 发布 `scenes/*.tar`、`sequences/*.tar`，
DataSynth 读取序列包并自动核对场景引用，生成 `training/*.tar`。两库逐序列归档并清理自有过程副本。
归档根由生成脚本的 `--archive-dir /data/odyssey-archives` 指定，目录名称和位置可自选；
该参数优先于 `ROBOODYSSEY_ARCHIVE_DIR`。同级源码开发安装默认使用上级 `archives/`，
普通安装默认使用当前工作目录的 `archives/`。批量脚本建议始终显式传入仓库外的绝对路径，
Builder 和 DataSynth 使用同一个根目录，`--output` 则指定独立的临时工作位置。

```bash
python3 -m roboodyssey archive-check '/data/odyssey-archives/sequences/<内容哈希>.tar'
python3 -m roboodyssey archive-list /data/odyssey-archives
```

`archive-check` 校验单个包；`archive-list` 按需生成可重建的 `catalog.json` 和 `README.md`，
读取归档不依赖这两个索引。Benchmark 的运行输出与保留行为按 [输出说明](docs/OUTPUTS.md) 执行。
当前归档实现仍保留生产者的部分状态和收据；单机并行调度、状态集中管理及批次结束清空工作区是后续工作，
不属于当前已经实现的能力。

## 开发检查

```bash
python3 -m roboodyssey check
python3 -m roboodyssey inventory --check
```

完整文档见 [docs 索引](docs/README.md)，逐文件清单见 [FILE_MAP](docs/FILE_MAP.md)。默认 Stretch3 profile 和机器人 USD 随 wheel 分发；场景资产、发布数据、模型源码及权重另行提供；第三方声明见 [NOTICE](NOTICE)。
