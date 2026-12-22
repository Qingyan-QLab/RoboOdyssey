"""Generate/check a source file map without importing the inspected modules."""
import argparse
import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = 'docs/FILE_MAP.md'
# This is the one maintained purpose registry. Tree, links and symbols
# are derived from files, so documentation cannot silently omit a new source.
PURPOSES = {
    'roboodyssey/contracts/swept.py': '运动路径扫掠碰撞检查。',
    'roboodyssey/runtime/session_prefix.py': '验证连续会话前缀、历史事件和序列衔接。',
    'roboodyssey/runtime/visual_gate.py': '对可视化观测执行可读性和风险门控。',
    'tests/test_fps_candidate.py': '固定动作时钟与帧状态隔离回归。',
    'tests/test_fps_archive.py': '异步观测归档顺序、校验和与异常传播回归。',
    'tests/test_pr4_runtime_integration.py': '协议迁移、显式外部 Agent、独立场景本体及传感器插件共存回归。',
    'tests/test_data_api_compatibility.py': 'SceneSpec 与 SceneVersion 公共入口分派、tar、哈希与混合格式拒绝回归。',
    '.gitattributes': '保留固定 SHA-256 的生成 USD 层字节，仅豁免这些资产的文件末尾空行检查。',
    '.gitignore': '实验结果、本地配置、环境、缓存和资产的版本控制排除规则。',
    '.github/workflows/test.yml': 'GitHub Actions 的完整独立 CPU 回归、视频工具安装与清单检查。',
    'AGENTS.md': '仓库贡献和验证约定。',
    'CHANGELOG.md': '发行版本变更与迁移说明。',
    'NOTICE': '第三方代码及授权声明。',
    'README.md': '简洁入口与分层文档导航。',
    'PROJECT_GUIDE.md': '稳定的架构边界和维护原则；逐文件清单集中在本页。',
    'environment.yml': '可选 Conda 主机环境依赖。',
    'requirements.txt': '主机 Python 的最小依赖。',
    'pyproject.toml': 'Python 包元数据、依赖、打包与测试配置。',
    'run_benchmark.sh': 'Bash 启动器：选择 Isaac/主机 Python，准备 ROS 环境并调用通用 run。',
    'docs/AGENT_INTEGRATION.md': '第三方 Agent 接入和适配示例。',
    'docs/PROTOCOL.md': 'Agent 请求/响应、动作、图像及记忆协议。',
    'docs/RULES.md': '运行与评分规则的唯一维护入口：连续性、预算、正式配置、修补、成功/排除、聚合、导航诊断。',
    'docs/LAUNCH.md': '实验配置、预检、进程管理、终止和来源记录。',
    'docs/ROBOTS.md': '圆柱与六种机器人选择、资产路径、运动边界及配置用法。',
    'docs/MOTION.md': '运动策略现状审计与 Stretch 预期设计：动作适配、碰撞、抓放、评分及分阶段验收。',
    'docs/EXPECTATIONS_AND_PLAN.md': '待审阅的职责与改动规划：三库数据约定、公共模块、状态边界及迁移验收。',
    'docs/OUTPUTS.md': '实验/运行/Session 的输出文件、证据引用和当前布局契约。',
    'docs/ARCHIVE_CONTRACT.md': '已确认的 Builder／DataSynth 归档目录、包内文件、外部模型结果路径与过程清理约定。',
    DOCUMENT: '自动生成的完整源码目录、文件用途。',
    '11.23重要框架改进说明.md': '框架改造目标、阶段、兼容与验收记录。',
    'docs/ARCHITECTURE.md': '核心、Agent 与合成的依赖关系及调用链。',
    'docs/SCENE_SESSION.md': '独立 Scene/Session 目录或 tar 的资源格式和用法。',
    'docs/README.md': '文档主题索引。',
    'roboodyssey/README.md': '核心库模块与公共入口导航。',
    'roboodyssey/data/README.md': 'Scene/Session 加载和发布包读取说明。',
    'roboodyssey/interaction/README.md': '通用 JSONL 协议与进程通信说明。',
    'roboodyssey/data/sources.py': '独立 Scene/Session 加载器、外部数据适配与 BenchmarkSuite。',
    'tests/test_external_sources.py': '目录/tar 加载、恶意归档拒绝及核心交互评分回归。',
    'roboodyssey/__main__.py': 'python -m roboodyssey 的入口，转发 CLI。',
    'roboodyssey/cli.py': '统一命令分发、环境检查与数据下载；按需导入各功能。',
    'roboodyssey/run.py': '通用评测参数、数据分流、Isaac/Agent 生命周期和结果汇总。',
    'roboodyssey/interaction/agent_api.py': '通过 JSONL 子进程协议与 Agent 交互，管理超时和退出。',
    'roboodyssey/interaction/stream.py': 'Agent 侧持续接收观测与独立推理线程、请求关联及示例视觉历史。',
    'roboodyssey/interaction/protocol.py': 'Agent 响应校验、协议版本、允许动作及统一动作名称读取。',
    'roboodyssey/interaction/protocol_schema.json': 'Agent JSON 消息的机器可读结构。',
    'roboodyssey/artifacts/layout.py': '结果布局唯一解析入口；共用 JSON/JSONL、文件与内容哈希、状态和证据引用。',
    'roboodyssey/artifacts/archive.py': 'Builder／DataSynth 共享归档发布、场景去重、完整读回校验及自有过程清理。',
    'roboodyssey/evaluation/requests.py': 'v5 完整请求的运行时 GT 判定与任务计分。',
    'roboodyssey/evaluation/native_navigation.py': '整机碰撞导航证据、离线重放与独立完成度评分。',
    'roboodyssey/evaluation/dynamic_navigation.py': '柜门交互前后导航证据、逐阶段验证和评分。',
    'roboodyssey/evaluation/navigation.py': '实际任务起点网格的带权最短路、机器人半径、目标区域和有序路线动态规划。',
    'roboodyssey/evaluation/transfer.py': '搬运剩余交付成本、真实抓放约束、可移除占据网格与进展乘效率评分。',
    'roboodyssey/evaluation/task_metrics.py': '版本化导航进展×路径效率、搬运/问答部分分、真实耗时和评分完整性。',
    'roboodyssey/evaluation/rescore.py': '显式历史重算、验证归档及真实状态重建参考地图、历史耗时和分组统计。',
    'roboodyssey/evaluation/report.py': '请求/Session/序列及能力统计的唯一汇总实现。',
    'roboodyssey/evaluation/task_diagnostics.py': '从真实 GT/动作日志复算逐任务评分、距离、路径与 reset；不渲染报告。',
    'roboodyssey/evaluation/metrics/qa.py': '问答归一化、公开区域名称及布尔答案判定。',
    'roboodyssey/launch/sequences.py': '序列选择、独立进程运行、共用进程组清理与集合汇总。',
    'roboodyssey/launch/provenance.py': '记录源码/数据/权重哈希、Git 状态和 Python 环境。',
    'roboodyssey/reporting/analyze.py': '统一离线分析分发：实验/集合递归、当前评分诊断和 HTML 索引。',
    'roboodyssey/reporting/request_audit.py': 'v5 请求、GT、来源失败和视频的修补审计。',
    'roboodyssey/reporting/task_diagnostics_report.py': '逐任务分数/导航/reset 的 HTML、CSV、JSON 和 Markdown 展示；共用评分报告入口。',
    'roboodyssey/runtime/environment.py': '当前请求运行器的环境接口。',
    'roboodyssey/runtime/wall_clock.py': '任务、Session 和场景的墙钟预算及独立进程监督。',
    'roboodyssey/runtime/session_runner.py': 'Agent 通信、观测流及完整请求执行入口。',
    'roboodyssey/runtime/observations.py': '真实时间 2 FPS 采样时钟与漏采审计；采到的帧立即交给发送方，不缓冲。',
    'roboodyssey/runtime/request_runner.py': 'v5 请求修补、真实状态、名称账本、连续历史和任务执行。',
    'roboodyssey/runtime/request_events.py': '任务/动作/reset/mutation 事件，GUI 和录像联动。',
    'roboodyssey/runtime/recording.py': 'CPU ffmpeg 录像、帧时间索引和编码器收尾。',
    'roboodyssey/scenes/dataset_loader.py': '发布场景集合、Session 和冻结资源的统一读取。',
    'roboodyssey/scenes/navigation_evidence.py': '评测与 Oracle 共用的 PhysX 导航证据身份校验。',
    'roboodyssey/scenes/isaac_backend.py': 'Isaac 应用启停、场景工厂、相机预热和视口接入。',
    'roboodyssey/scenes/isaac_env.py': 'Isaac 场景、相机、导航/搬运、碰撞、reset 及权威世界状态。',
    'roboodyssey/scenes/arrival_slices.py': '柜体的目标高度切片与进程内缓存。',
    'roboodyssey/scenes/request_evidence.py': '面向评分器的当前帧可见性与检查取证。',
    'roboodyssey/validation/dataset.py': '发布数据归档／集合／序列校验；文件与场景资产完整性检查。',
    'roboodyssey/validation/inventory.py': '静态扫描文件、用途和主要定义，生成/检查本页；不导入被扫描模块。',
    'roboodyssey/viewer/viewport.py': 'Isaac 视口相机绑定、窗口布局与渲染同步。',
    'roboodyssey/viewer/viewer_overlay.py': 'GUI 任务、状态、成功/失败和 reset 信息覆盖层。',
    'scripts/check_cpu.py': 'CPU 回归执行器，禁止导入模型或仿真 SDK。',
    'tests/test_runtime_v5.py': '请求追踪、录像、Isaac 后端与预检之外的运行回归。',
    'roboodyssey/evaluation/reference.py': '私有评分参考入口，独立于可执行 Oracle 策略。',

    'roboodyssey/scenes/robot_body.py': '本体选择、CPU 列表/校验、USD 配置与资产身份；高层身体位置/朝向同步。',
    'tests/test_robot_body.py': '默认 Stretch3、官方身份、场景半径匹配、多本体选择、资产完整性和相机/身体分离回归。',
    'scripts/bootstrap.sh': '创建/安装最小主机 Python 环境。',
    'scripts/check_request_evidence.py': '真实 Isaac 当前帧可见性取证检查；需要 GPU。',
    'scripts/run_request_diagnostics.py': '完整发布序列上的私有失败注入诊断；--prepare-only 仅校验选择，实际执行需要 Isaac。',
    'scripts/render_sequence_demo.py': '运行指定序列并合并通过任务成功校验的会话录像。',
    'scripts/render_oracle_demo.py': '使用 DataSynth 执行首个序列并编码真实相机帧。',
    'scripts/watch_oracle_recordings.py': '本地 Oracle 双 GPU 视频录制进度页面。',
    'tests/test_benchmark.py': '发布数据、显式数据路径 CLI 及模型接口基础回归。',
    'tests/test_observations.py': '固定时钟、慢 Agent 持续收帧、阻塞接收/渲染失败和 JSONL 通信 CPU 回归。',
    'tests/test_contextual_requests.py': 'v5 请求、实际 GT、名称/指代与评分契约回归。',
    'tests/test_project_workflow.py': '结构化输出、统一入口、源码清单、分析和托管进程生命周期回归。',
    'tests/test_scene_sequences.py': '场景多序列选择、隔离进程及集合汇总回归。',
    'tests/test_task_diagnostics.py': '正式分、目标顺序、导航距离、路径及 reset 诊断回归。',
    'tests/test_navigation_evidence.py': '导航证据跨版本保存与场景、本体身份校验回归。',
    'tests/test_dynamic_navigation.py': '柜门动作分阶段导航证据、顺序目标与快照校验回归。',
    'tests/test_navigation_arrival.py': '隔墙、门洞、窄缝、物体接近与地点路径距离的统一到达区域回归。',
    'tests/test_arrival_snapshot.py': '目标障碍层生成、支撑物、墙体重叠及实际环境地图一致性回归。',
    'tests/test_arrival_replay.py': '新旧到达规则、已完成排除及在线/离线成功证据一致性回归。',
    'tests/test_arrival_runtime.py': '真实请求运行器的障碍到达、派发排除、证据保存与复评分回归。',
    'docs/validation/navigation_arrival_20261127.md': '导航障碍到达规则的 CPU/安装包验收、真实模拟器未通过项与版本边界。',
    'tests/test_evaluation_metrics.py': '部分得分、绕路/墙体/目标顺序、reset 计费、参考哈希及新旧评分回归。',
    'tests/test_transfer_metrics.py': '搬运连续进展、抓放范围/偏移、错误放置、绕路/reset、参考保存和证据完整性回归。',
    'roboodyssey/data/archive.py': '归档目录接口、场景自动绑定、随读取生命周期清理的临时展开；旧发布包解析。',
    'roboodyssey/data/frozen.py': '场景/版本/序列 manifest、共享资源、冻结契约校验和最小 mutation 上下文；不编译任务。',
    'docs/DATA_FORMAT.md': 'session.tar 发布层级、缓存、版本、共享引用、校验和公开/私有边界。',
    'tests/frozen_data.py': '选择仓库内已冻结合成样例并写入临时测试归档；不调用任务生成器。',
    'tests/fixtures/contextual.json': '合成回归数据：场景、已冻结场景变体、模板/GT 和语言目录。',
    'tests/test_published_data.py': '发布 tar/包装目录、缓存/篡改拒绝、任务顺序、独立导入及真实 mutation 几何回归。',
    'roboodyssey/contracts/LICENSE': '迁入运行契约与合成测试样例代码的原 MIT 版权和许可。',
    'roboodyssey/contracts/language.py': '情境日历、历史时间、公开语言、名称和冻结语言目录的统一校验/渲染。',
    'roboodyssey/contracts/contextual.py': 'v3 实际状态归一化、名称/历史/GT 修补、失败因果和 mutation 决策。',
    'roboodyssey/contracts/doors.py': '冻结开门策略、USD 门几何应用与回读验证。',
    'roboodyssey/contracts/navigation_io.py': '无 pickle 的导航 NPZ 读取与确定性测试数据写入。',
    'roboodyssey/contracts/placement.py': '实际状态下地面放置、碰撞和可接近性几何计算。',
    'roboodyssey/contracts/raster.py': '房间/对象几何与开门策略的动态碰撞栅格。',
    'roboodyssey/contracts/references.py': '元数据对象身份、区域名称、真实历史和位置变化的统一指代校验/修补。',
    'roboodyssey/contracts/requests.py': '完整请求的实际历史记录、旧契约修补和 mutation 放置校验。',
    'roboodyssey/contracts/navigation.py': '地面网格、对象标签、接近位置、路径和 mutation 连通性校验。',
    'roboodyssey/contracts/state.py': '对象真实几何、位置签名、冻结参考缓存和哈希。',

    'roboodyssey/contracts/planned_history.py': '预计事件与位置账本；明确不代表执行观察。',
    'roboodyssey/contracts/planning.py': '复用请求修补与几何的 CPU 预计序列推演；不可冒充正式参考。',
    'roboodyssey/contracts/snapshots.py': '计划/实际来源隔离、状态版本、快照分支与缓存失效。',
    'roboodyssey/data/api.py': '当前格式场景、独立 sequence、集合与绑定的公共读取入口。',
    'roboodyssey/runtime/capture.py': '可选原始 RGB/depth、实际状态、位姿与帧引用归档。',
    'roboodyssey/runtime/policy.py': '私有策略适配与公共 sequence 执行、真实环境工厂及来源记录。',
    'roboodyssey/scenes/lighting.py': '准备与执行共用的显式基准照明配置，记录参数并拒绝静默失败。',
    'roboodyssey/scenes/camera.py': '延迟加载 Isaac 的共用场景打开与持久相机采集。',
    'roboodyssey/validation/check.py': '源码 CPU 回归与独立 wheel 冒烟检查，禁止仿真/模型导入。',
    'docs/PUBLIC_API.md': '三库当前公共 API、来源/状态/参考边界及独立 wheel 用法。',
    'tests/test_public_data.py': '独立场景、分离 sequence 与身份/版本/哈希绑定回归。',
    'tests/test_policy_runtime.py': '实际执行、私有输入、原始采集引用及状态分支隔离回归。',
    'tests/test_planned_projection.py': '预计语义修补、历史边界、来源拒混与失败原子性回归。',
    'roboodyssey/reference_oracles/types.py': '实验参考的轻量状态来源和结果类型，不导入 restools。',
    'roboodyssey/reference_oracles/navigation.py': '独立版本 restools 点到点参考、快照和搜索预算。',
    'roboodyssey/reference_oracles/reference.py': '实验性有限候选任务参考，区别预算耗尽与不可达。',
    'roboodyssey/reference_oracles/answers.py': '基于显式场景与历史来源的共享房间答案计算。',
    'roboodyssey/reference_oracles/ORIGIN.md': '从 DataSynth 迁入的实验参考代码来源与依赖边界。',
    'tests/test_reference_oracles.py': '可选 restools 参考算法迁入回归，缺 extra 时明确跳过。',
    'roboodyssey/reporting/compare.py': '严格按数据与评测条件配对比较，保留失败、缺失与独立重复样本。',
    'tests/test_comparison.py': '比较条件拒混、缺失/失败、重复 attempt 与配对汇总回归。',
    'roboodyssey/launch/batch.py': '通用串行实验清单、独立attempt、有限基础设施重试与取消清理。',
    'tests/test_batch.py': '真实CPU子进程故障注入，验证重试保留、失败不筛选、超时和取消终态。',
    'tests/test_wall_clock.py': '验证各层墙钟到期能停止阻塞进程，以及正常结束会解除截止时间。',
    'docs/BATCH.md': '通用批次配置、新尝试重试/停止及严格配对比较用法。',
    'tests/test_scene_camera.py': '共享相机矩形视野比例与资源关闭回归。',
}
SKIP_DIRS = {'.git', '.venv', '.cache', '.pytest_cache', '__pycache__', 'results', 'archives',
             'outputs', 'dataset', 'dataset_downloads', 'node_modules', 'build', 'dist'}


def source_files(root):
    """Prune generated/local trees before descending; also works without Git."""
    def walk(folder):
        for path in sorted(folder.iterdir()):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or path.name in SKIP_DIRS or path.name.endswith('.egg-info'):
                continue
            if path.is_dir():
                yield from walk(path)
            elif not (path.suffix in {'.pyc', '.pyo'} or '.local.' in path.name):
                yield relative
    return sorted(set(walk(root)) | {DOCUMENT})


def describe(root, name):
    path = root/name
    definitions = []
    if path.suffix == '.py':
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=name)
        definitions = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                       and not node.name.startswith('_')]
        doc = ast.get_docstring(tree) or ''
        if path.name == '__init__.py':
            return 'Python 包入口。' + ((' ' + doc) if doc else ''), definitions
    purpose = PURPOSES.get(name)
    if purpose is None and name.startswith('roboodyssey/scenes/robot_assets/'):
        purpose = '独立 wheel 内的固定 Stretch3 profile、USD 依赖、来源记录或上游许可；用于默认本体与资产完整性校验。'
    if purpose is None:
        raise ValueError('请补充文件用途 PURPOSES: ' + name)
    return purpose, definitions




def render(root=ROOT):
    root = Path(root)
    files = source_files(root)
    stale = set(PURPOSES) - set(files)
    if stale:
        raise ValueError('文件用途登记已过期: ' + ', '.join(sorted(stale)))
    groups = defaultdict(list)
    tree = {}
    for name in files:
        purpose, definitions = describe(root, name)
        symbols = ', '.join('`' + s + '`' for s in definitions[:8])
        if len(definitions) > 8:
            symbols += f' 等 {len(definitions)} 个定义'
        groups[str(Path(name).parent)].append(
            f'| [{Path(name).name}](../{name}) | {purpose} | {symbols or "—"} |')
        branch = tree
        for part in Path(name).parts:
            branch = branch.setdefault(part, {})
    lines = ['# 项目文件清单', '',
             '由 `python -m roboodyssey inventory` 生成；`python -m roboodyssey inventory --check` 检查遗漏和过期。',
             '只维护生成器中的文件用途；目录、链接和主要定义从源码提取。无需同步改写 PROJECT_GUIDE。', '',
             f'本页逐项列出 **{len(files)} 个源码、配置、文档和测试文件**。',
             '不导入被检查模块，不读取模型、视频或场景资产内容，不启动 Isaac/GPU。',
             '运行产物/本地文件按末尾目录模板说明，不逐项列出每次实验产生的重复文件。', '',
             '核心使用 `python -m roboodyssey`；被评 Agent 和数据合成位于独立仓库。',
             'scripts 只保留安装、联合启动及专项检查；重复包装入口已移除。',
             '数据可由发布包或独立 Scene/Session 目录及 tar 提供；统一 analyze 写入新目录。', '',
             '## 完整源码目录', '', '```text', 'RoboOdyssey/']
    def emit(branch, prefix=''):
        items = sorted(branch.items(), key=lambda item: (not bool(item[1]), item[0]))
        for i, (name, children) in enumerate(items):
            last = i == len(items)-1
            lines.append(prefix + ('└── ' if last else '├── ') + name + ('/' if children else ''))
            if children:
                emit(children, prefix + ('    ' if last else '│   '))
    emit(tree)
    lines += ['```', '', '## 文件内容与职责', '']
    for group, rows in sorted(groups.items(), key=lambda item: (item[0] != '.', item[0])):
        lines += ['### ' + ('根目录' if group == '.' else group), '',
                  '| 文件 | 内容 / 作用 | 主要函数 / 类 |', '|---|---|---|', *rows, '']
    lines += ['## 动态目录与本地文件', '',
              '| 目录 / 文件 | 内容与维护方式 |', '|---|---|',
              '| 仓库外 `archives/`、`work/` | Builder／DataSynth 共享冻结输入与最终结果；两库的工作过程在逐序列归档校验后清理。目录与包内文件见 [ARCHIVE_CONTRACT.md](ARCHIVE_CONTRACT.md)。 |',
              '| 本地 `results/`（诊断） | 显式保留的运行证据；不提交 GitHub。详情见 [OUTPUTS.md](OUTPUTS.md)。 |',
              '| 外部数据目录（可选本地 `dataset/`、`dataset_downloads/`） | 数据由使用者提供，通过 --dataset/配置指定；不随源码分发或生成。 |',
              '| `.venv/`、`*.egg-info/`、`build/`、`dist/` | 可重建的安装/打包文件。 |',
              '| `__pycache__/`、`.pytest_cache/`、`.cache/`、`*.py[cod]` | 可重建缓存，不属于项目接口。 |',
              '| `.git/` | Git 元数据和 LFS 对象。 |', '',
              '新增文件需补充 `roboodyssey/validation/inventory.py` 中的用途（包入口自动识别），',
              '然后运行 `python -m roboodyssey inventory`。文件新增/删除、主要定义变化或清单被手工改动后，',
              '`--check` 会返回非零；生成不带时间戳，不因重复执行产生无意义差异。', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='fail if the file map is incomplete or stale; do not write')
    args = parser.parse_args(argv)
    try:
        text = render()
    except (ValueError, SyntaxError) as exc:
        parser.exit(1, str(exc) + '\n')
    path = ROOT/DOCUMENT
    if args.check:
        if not path.is_file() or path.read_text(encoding='utf-8') != text:
            parser.exit(1, 'File map is stale; run python -m roboodyssey inventory\n')
        print('File map is complete and current.')
    else:
        path.write_text(text, encoding='utf-8')
        print(path)
    return 0
