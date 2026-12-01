# Builder 与 DataSynth 批量归档目录

本目录约定已于 2026-12-01 经用户确认，仅规范 Builder 与 DataSynth。两库保留源码、运行配置、必要文档与测试；批量输入、生成结果、运行记录和打包副本放在仓库之外。Benchmark 沿用现有输出目录、证据、日志与报告行为。

## 1. 仓库外的唯一交付目录

```text
<数据根>/
├── archives/                         Builder／DataSynth 共用的长期交付目录
│   ├── scenes/<内容身份>.tar         SessionBuilder：每个冻结场景版本一份
│   ├── sequences/<内容身份>.tar      SessionBuilder：每条完整冻结序列一份
│   ├── training/<内容身份>.tar       DataSynth：每次有效完整序列执行一份 UDS 包
│   ├── catalog.json                  可选，按需重建的文件与身份索引
│   └── README.md                     可选，按需重建的逐包审查清单
└── work/                             运行工作区；不作为仓库间接口
    ├── builder/                      指定的恢复状态、失败摘要；临时场景／序列随收尾清理
    └── datasynth/                    批次状态、归档收据与紧凑汇总／失败摘要
```

`work/` 下名称由调用方指定；输入展开另用自动清理的系统临时目录。归档根由两库的 `--archive-dir` 或共享的 `ROBOODYSSEY_ARCHIVE_DIR` 设置。本机默认根为三仓库上级的 `archives/`。
Builder 准备与 DataSynth 执行要求显式提供工作输出位置。Benchmark 的结果目录由原有入口与配置决定。

上图 `work/` 描述当前实现：批次结束仍有状态与收据。已确定的后续目标是将状态收敛为临时任务表，
运行或中断恢复期间保留；所有任务成功或重试耗尽后删除任务表和工作目录，有失败才另留一份简短批次摘要。
`jobs.db` 不归档。并行调度、归档内样本身份及不依赖收据的完成识别尚待实现，不能提前删除当前恢复依赖的状态。

### 自定义归档路径

`archives` 是用途名称，根目录不必叫这个名字。脚本参数优先级为：
`--archive-dir` → `ROBOODYSSEY_ARCHIVE_DIR` → 默认目录。
公共核心使用同级源码开发安装时，默认三库上级的 `archives/`；普通安装时默认当前工作目录的 `archives/`。
命令行相对路径以启动目录为准；批量脚本建议显式指定绝对路径。

| 入口 | 归档路径参数 | 工作位置 |
|---|---|---|
| `odyssey-scene-prepare` | `--archive-dir /data/odyssey-archives` | `--output /data/work/scene` |
| `odyssey-task-plan` | 同上 | `--demo` 用 `--output`；生产序列在自动管理的工作 collection 中生成，恢复状态用 `--batch-state` |
| `odyssey-synthesize rollout`／`batch` | 同上 | `--output /data/work/run` 或批次目录 |
| `odyssey-synthesize finalize` | 同上 | 位置参数指定待收尾的原始运行目录 |

归档根与工作目录分开，正常批量运行使用同一归档根发布场景、序列和训练包。
脚本打印实际归档路径；下游使用该路径，不猜测文件名。仅改变输出路径不会自动搬迁历史归档。
如需搬迁已有输入，应整体保留 `scenes/` 与 `sequences/` 的相对关系。

```bash
odyssey-task-plan --demo --output /data/work/builder-demo --archive-dir /data/odyssey-archives
python -m roboodyssey archive-list /data/odyssey-archives
```

`archive-list` 按需生成审查清单；它不是每条任务完成的必要步骤，不应由多个工作进程同时改写公共索引。

文件名是包内容清单的 SHA-256 身份，不是整个 tar 文件的 SHA-256。清单记录每个文件的 SHA-256，引用记录整个目标 tar 的 SHA-256。不同内容产生不同文件名；已有相同包校验后复用。一个序列可以有多次评测或多种合成策略，每次结果分别归档。

## 2. SessionBuilder 归档内容

场景包只保存一份共享资产，序列包通过相对路径与哈希引用场景包。

```text
scenes/<内容身份>.tar
├── archive_manifest.json             包内文件清单、哈希、场景版本
├── scene_version.json                冻结场景契约
├── scene_metainfo.json
├── scene_understanding.json
├── scene.usdz                        存在场景资产时保留
├── navigation.npz
├── manipulation.json
├── public_language_profile.json
├── environment_setup.json
├── names.json
├── initial_state.json
└── preparation_report.json

sequences/<内容身份>.tar
├── archive_manifest.json             引用 scenes/<内容身份>.tar
├── dataset_manifest.json             序列身份、Session 列表、文件哈希
├── sessions/<session_id>/session.json 公开任务与指令
└── private/
    ├── scene/runtime_scene_cache.json 执行所需冻结场景语义
    ├── build/
    │   ├── scenario_plan.json        冻结意图与生成参数
    │   ├── audit_report.json         冻结一致性检查
    │   ├── coverage_report.json      任务覆盖信息
    │   ├── capability_report.json    能力与难度信息
    │   ├── language_catalog.json     有对应数据时保存
    │   ├── scene_analysis.json       有对应数据时保存
    │   └── generation_config.json    有对应数据时保存
    └── sessions/<session_id>/
        ├── ground_truth.json
        ├── templates.json
        ├── mutations.json
        ├── history.json
        ├── name_ledger.json          有对应数据时保存
        ├── mutation_schedule.json    有对应数据时保存
        └── request_history.json      有对应数据时保存
```

`private/build/` 中上述文件属于当前冻结契约，供读取、审查与执行绑定；它们随序列长期保存。新生产默认不保存完整模型请求／响应、请求审计副本或审查 HTML。修改冻结契约的保留范围需同步修改消费者。
其中报告、生成方案等文件尚需逐项审查是否可合并或减少，当前清单不代表已经完成最小化。

## 3. 外部被测模型结果

需要已有被测模型执行结果时，在 DataSynth 策略配置里单独填写原 Benchmark 运行目录：

```json
{
  "kind": "behavior",
  "replay_run": "/data/benchmark-results/<实际运行目录>",
  "recover": true
}
```

路径可位于任意已存在的数据位置。rollout 的相对路径以策略 JSON 所在目录为基准；batch 的相对路径以作业 JSON 为基准。输入必须有完整 Benchmark 执行记录与精确场景／序列绑定，不能用评分摘要代替。DataSynth 读取原结果并记录路径、来源哈希，不复制、改写、归档或清理该外部结果目录。合成输出和归档目录必须与该来源分开。

## 4. DataSynth 归档内容

```text
training/<内容身份>.tar
├── archive_manifest.json             引用 sequences/<内容身份>.tar
├── results.json                      同一次执行的评分、配置和来源
└── uds/
    ├── COMMITTED
    ├── release.json                  UDS 契约与分词器身份
    ├── storage_validation.json
    ├── training_validation.json
    ├── assets/
    │   ├── COMMITTED
    │   ├── manifest.json
    │   └── shards/shard-*/            最终媒体二进制、索引和必要元信息
    └── views/robot-agent-message-v3/action-prediction-v1/
        ├── COMMITTED
        ├── manifest.json
        ├── integrity.json
        ├── asset_refs.json
        ├── sequences.jsonl
        ├── source_mapping.jsonl
        └── shards/shard-*/            token、动作目标、训练掩码与索引
```

最终媒体与序列历史属于 UDS 内容，保存在包内。原始 run、原始／增强采集副本、结构化转换目录和临时 UDS 在归档校验后删除。UDS 包包含 DataSynth 自己同次执行的评分；不接管外部 Benchmark 结果的存储。
UDS 当前输入为带执行证据的结构化轨迹，不接受旧参考回放转换输出；采用 UDS 不意味着必须删除参考回放转换能力。
`COMMITTED` 表示包已完成相应存储校验，实际训练尚未验收时 `training_validation.json` 明确记录 `not_run`。

## 5. 跨仓库接口和清理时机

```text
SessionBuilder scenes/*.tar → SessionBuilder sequences/*.tar
                                       └→ DataSynth training/*.tar
外部 Benchmark 原始结果目录 ── 显式 replay_run 路径 ──┘
```

每条完整序列处理完立即归档。结果包与输入包使用同一归档根，引用只用相对路径和目标哈希；整体移动归档根后仍可解析。`catalog.json` 和 `README.md` 是可重建索引，包内清单才是读取依据。

当前流程：完成 → 校验 → 写归档 → 全部读回核对 → 发布并写收据 → 删除原始采集和转换副本。
执行失败按既定次数重试，目前每个失败尝试各保留简短摘要；已有有效结果的转换／归档失败保留待恢复工作。
DataSynth 的归档失败仍可能中止批次，独立失败隔离与统一摘要待后续改造。显式 `--keep-work` 用于诊断。

后续并行管理以单机、多 GPU、每卡可配置多个任务为目标；Builder／DataSynth 可独立运行，并可由可选编排连接。
同一冻结序列和策略可配置多个样本，逻辑样本身份与 GPU、工作进程、重试次数分离。
仅活动任务展开输入，单任务完成即清理；批次结束从归档识别已完成样本后才可删除全部状态。
这些目标尚未由当前串行批处理实现。模块改名、旧功能删除需分别审核，数据规模及并行数量待实测再定。

`migrations/*.json` 和已有历史 `benchmark/` 包只涉及已经完成的历史迁移，不属于后续两库每条序列的正常产物。历史冻结包可能含旧版 HTML／请求文件，保持冻结身份；上面列的是新批量生产目录。
