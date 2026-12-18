# Graph2Edits P1｜服务器 Agent 运行手册

**任务是验证观察器会不会改变 Graph2Edits 的预测。** 使用现有环境、作者公开权重 Bpub 和 USPTO-50K 的未知反应类别设置。先做固定 32 条 valid 的同权重回归。一致性通过且全量验证也已获授权，才运行全量 valid。任务完成或受阻后，按第 6 节用中文汇报。

| 当前情况 | Agent 应做的事 |
| --- | --- |
| 已有任务、已有输出或中途断开 | 先核对队列、进程、日志、`runs/` 和实际 `run_id`。已完成的结果直接验收，运行中的任务只查进度，中断见第 7 节。 |
| 新任务，环境已准备好 | 按第 1–4 节核对环境、输入和 32 条回归。沿用现有解释器，缺依赖时报告影响，不安装、升级或重建环境。 |
| 只有 32 条授权 | 回归结束即停，交付准备与回归结果。即使通过也不要执行 `valid`。 |
| 服务器位置、执行权限、资源或预算未确认 | 标记 `WAITING_FOR_SERVER`，列出缺项。不要自行申请资源、切换节点、提交作业或付费。 |

**执行顺序**　已有环境 → 核对配置 → `check` → `smoke` → 核对或获取五个输入 → `prepare` → `parity` → 按授权决定是否执行 `valid` → 汇报。没有权限的步骤应标明原因，依赖它的后续步骤暂停。

统一从 [p1.sh](p1.sh) 启动。它调用 [p1_entry.py](p1_entry.py) 进入 [命令行入口](retroexp/__main__.py)，由 [runtime.py](retroexp/runtime.py) 检查运行条件，再由 [pipeline.py](retroexp/pipeline.py) 执行选定动作。每条命令都在前台运行，不会自动启动下一步。

只在用户已授权的 Linux 计算节点执行。模型只用**分配给本任务的一张 GPU**，无 GPU 立即停止，不回退 CPU 或 MPS。服务器 CPU 可做预处理、文件核对和统计。禁止训练、访问 test、进入 P2 或 KGCL。不要直接执行快照中的脚本。使用已经给出的授权，无需重复询问。本文和配置文件都不产生新权限。

## 1. 核对包和已有环境

若已解压，进入 `Graph2Edits_P1/`，从内部校验开始。若还未解压，将 ZIP 与配套的 `.zip.sha256` 文件置于同一空目录，在那里执行下列命令。不要把不同版本解压到同一工作目录。每条命令失败都应停下核对原因。

```bash
sha256sum -c Graph2Edits_P1_Server.zip.sha256
unzip -n Graph2Edits_P1_Server.zip
cd Graph2Edits_P1
```

以下命令都从解压后的项目根运行。先确认当前是核准的计算节点和已有环境，再执行。

```bash
sha256sum -c SHA256SUMS
export P1_PYTHON="${P1_PYTHON:-$(command -v python3)}"
"$P1_PYTHON" -I -B -V
bash p1.sh --help
```

若现有环境使用其他解释器，显式把 `P1_PYTHON` 设为其绝对路径。入口使用 `-I -B`，不会依赖用户目录或 `PYTHONPATH`。需 RDKit、NumPy、joblib、可用的 NVIDIA 驱动和 CUDA 版稳定 PyTorch ≥ 2.6.0，且能受限读取原版的非 ZIP 权重。版本号本身不能证明兼容，实际检查见第 2 节。

## 2. 确认资源和配置，先检查再运行

已有 `configs/p1.server.json` 时直接审阅，勿覆盖。仅在首次配置时执行下列命令。

```bash
bash p1.sh init
```

`init` 只创建 `inputs/` 和**默认禁用**的运行配置。它会预填当前主机、项目根、解释器前缀、Slurm 分配号及可见设备。对照 [配置模板](configs/p1.server.example.json) 核实下列字段。不要把密钥、令牌或连接串写入文件。

| 配置项 | 填写和检查方式 |
| --- | --- |
| `host`、`project_root`、`python_prefix`、`inputs_dir` | 核对实际主机名、当前项目根、已有 Python 的 `sys.prefix` 和输入目录。使用已存在的物理绝对路径。输入不能是链接、test 路径、项目根或 `runs/`。 |
| `scheduler`、`allocation_id` | Slurm 使用 `"slurm"` 和与 `SLURM_JOB_ID` 相同的字符串。获准直连节点使用 `"direct"` 和 `null`。换节点、环境或分配后重新核对。 |
| `cuda_visible_devices` | 必须与 `CUDA_VISIBLE_DEVICES` 完全相同，使用字符串，只允许一个已分配设备。保留调度器映射。直连时只在确认分配后显式指定，不猜卡号。进程内设备必须为 `cuda:0`。 |
| `cpu_threads`、`min_available_ram_mib`、`min_free_disk_mib`、`min_free_vram_mib` | 按实际分配填正整数。模板中的值是可调启动下限。五项输入合计约 41 MB。全量运行需另留分片及汇总空间。若输入在另一卷，也核对该卷。 |
| `wall_seconds`、`expires_utc` | 单次允许秒数与授权到期时间，UTC 格式 `YYYY-MM-DDTHH:MM:SSZ`。取较早的限制。多次调用的累计费用仍受用户总预算约束。 |
| `approved`、`prior_jobs_checked`、`cost_limit_acknowledged` | 仅在实际核准、查过重复作业和确认预算后分别设为 `true`。 |
| `actions` | 按本次授权填写。例如已有全部输入且获准到 32 条时可填 `["check","smoke","prepare","parity"]`。无授权的动作不加入。 |
| `network_inputs_approved` | 只有获准下载第 3 节文件时才设为 `true`，并把 `"fetch-inputs"` 加入 `actions`。已有输入时不需要。 |
| `trust_pinned_checkpoint` | 核实模型来源、许可和本次使用权限后才设为 `true`。`parity` 和 `valid` 均需此项。 |

环境已具备时，先执行获准的检查。检查通过后再做手工状态测试。无需先下载数据。

```bash
bash p1.sh check
```

**验收环境。** 退出码 0，输出 `environment`、`resources.gpu`、`synthetic_legacy_probe=true`。记录 Python、PyTorch、CUDA、RDKit、NumPy、joblib 版本和 GPU 型号、可用显存、实际张量设备。程序会用一个临时 CUDA 张量检查受限旧格式读取，此时还没有验证真实权重。环境不符时保留错误并停下，不要关闭 `weights_only`。

```bash
bash p1.sh smoke
```

**验收工程路径。** 查看本次 `hand_checks.json`、`smoke_search.json` 和完成标记。检查断键、键级改变、新增原子、停止、并列、无邻居、填充、单条与混批、观察器开关及搜索。这里用未训练权重，只验证代码路径。成功也不能代替 32 条真实回归。

## 3. 数据集和预训练权重从哪里下载

使用 [Graph2Edits 作者仓库的固定提交](https://github.com/Jamson-Zhong/Graph2Edits/tree/b12e97391c378e46e79e617d80017e95b21bba65) 中的 **USPTO-50K**。下表是本包仅需的五个文件。文件名为直链，完整 SHA-256 见包内[来源清单](records/P0/evidence/upstream_manifest.csv)。不要下载整库或其他划分。

| 文件直链 | 用途 | SHA-256 前 12 位 |
| --- | --- | --- |
| [raw_train.csv](https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/b12e97391c378e46e79e617d80017e95b21bba65/data/uspto_50k/raw_train.csv) | 原始训练行及来源核对 | `96dd3f57546d` |
| [canonicalized_train.csv](https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/b12e97391c378e46e79e617d80017e95b21bba65/data/uspto_50k/canonicalized_train.csv) | 提取编辑和建立训练词表 | `7ccf0b70e4c4` |
| [raw_valid.csv](https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/b12e97391c378e46e79e617d80017e95b21bba65/data/uspto_50k/raw_valid.csv) | 原始验证行及来源核对 | `f054f2db0e61` |
| [canonicalized_valid.csv](https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/b12e97391c378e46e79e617d80017e95b21bba65/data/uspto_50k/canonicalized_valid.csv) | 生成参考轨迹和验证清单 | `5a4c2b9f57dc` |
| [epoch_123.pt](https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/b12e97391c378e46e79e617d80017e95b21bba65/experiments/uspto_50k/without_rxn_class/27-06-2022--10-27-22/epoch_123.pt) | 无反应类别的公开 Bpub 权重 | `e82cdff19ac1` |

五个文件都应直接放在 `inputs_dir` 下，不再嵌套原仓库目录。默认布局如下。

```text
Graph2Edits_P1/
├── p1.sh
├── configs/p1.server.json
└── inputs/
    ├── raw_train.csv
    ├── canonicalized_train.csv
    ├── raw_valid.csv
    ├── canonicalized_valid.csv
    └── epoch_123.pt
```

- **已有文件**时，直接指向服务器已授权的输入目录。程序按原始字节校验。不要自行改换行符、重排、转码或重新规范化。
- **缺少文件且有网络下载权限**时，优先使用下列命令。它只从固定提交取上述五项，跳过已匹配项，拒绝重定向、哈希不符和覆盖。正常结束会输出五项摘要。
- **离线或无下载权限**时，列出缺少的文件和上表链接。若已有四份 CSV，可按授权先做 `prepare`。缺权重不能做真实回归，不用随机权重补位。

```bash
bash p1.sh fetch-inputs
```

上游 [MIT 许可](records/P0/snapshot/Graph2Edits-b12e973/LICENSE) 随代码保留。数据和权重的使用范围需按其来源及已有授权确认。

## 4. 运行准备、32 条回归和全量验证

**按顺序单步执行。** 对每步记录实际命令、UTC 时间、退出码和程序打印的 `run_id`。若已有同配置完成记录，先按第 5 节核验并复用。不要自动串联到全量运行。

### A. 在服务器生成数据清单

```bash
bash p1.sh prepare
```

只需服务器 CPU 和四份 CSV。程序核对固定哈希、行数、源 id 与类别顺序，再用规范化表提取编辑。反应 ID 由版本、划分和一基源行号构成。专利 id 有重复，不可单独当主键。只用 train 生成词表，valid 中词表外（OOV）及超过 9 步的记录会单列，不能据此缩减验证分母。

检查 `data_flow.csv` 中 train、valid 的 `source_rows` 分别为 40,008 和 5,001，分别核对保留数及各类排除数。**全量分母取 valid 的 `official_eligible`，不能直接填 5,001。** 记录 `data_manifest.json` 中的词表大小、数据摘要和重复/重叠提示。

### B. 在同一张 GPU 上做 32 条真实回归

```bash
bash p1.sh parity --backbone Graph2Edits --split valid --limit 32
```

程序核验准备任务、已固定的无类别权重和有序词表。先用真实权重做手工状态检查，再从合格 valid 记录中按稳定 ID 的 SHA-256 排序取前 32 条。原版和包装版使用同一权重、词表及设备，比较独立构造的参考输入、逐步 logits、历史状态、实际动作、逐轮保留顺序、首位候选和最终集合。FP32 的 `atol` 和 `rtol` 均为 `1e-5`。

**第一处停止点。** 检查本次 `parity.json`。只有以下各项同时成立才算回归通过。

- 本次 `manifest.json` 状态为 `COMPLETE`，`COMPLETE` 标记及其引用的文件摘要全部匹配。
- `verified_trained_weights=true`、`hand.passed=true`、`gate.passed=true`、`gate.count=32`，`gate.failed_ids` 为空，`cases` 恰好包含固定面板的 32 条记录。
- 报告 `gate.max_abs` 和所有离散差异。数值验收按绝对和相对容差联合判断。检查原图无键、并列、路径截断等异常。不能用更换样本、放宽容差或跳过失败来放行。

**32 条通过只说明这批输入上的观察器一致性，不能作为模型准确率。** 未获全量授权时在此汇报并停止。通过后按实测耗时、峰值显存和磁盘余量核算全量预算，不能把双路回归时间直接当成全量单路吞吐。

### C. 仅在回归通过且全量已获准后运行

核准全量范围和资源，将 `"valid"` 纳入本次 `actions`。保持代码、权重、准备结果、依赖版本和 GPU 型号一致，使用相同运行根。程序会重新核验前序清单和回归结论。

```bash
bash p1.sh valid --backbone Graph2Edits --split valid
```

全量先从产物独立解码，再用参考动作重放。固定 `beam=10`、`step_beam=10`、`max_steps=9`。保留上游每步概率舍入、并列处理和原始返回名次，候选之间不提前去重。按去映射、保留立体的组分集合比较。有效搜索没有完成路径按未命中记录，技术中断和缺片必须先恢复，不能计为未命中。

## 5. 服务器应保留哪些产物

以程序打印的确切 `run_id` 定位 `runs/<run_id>/`。不要按文件修改时间猜测，也不要拼接不同尝试的文件。`init`、`check`、`fetch-inputs` 不产生正式的任务清单，保存其退出码及必要的脱敏输出即可。

| 动作 | 在相应运行目录检查的文件 | 完成要求 |
| --- | --- | --- |
| `smoke` | `hand_checks.json`、`smoke_search.json` | 两个工程检查均通过。手工检查先失败时可能没有后一文件。 |
| `prepare` | `data_flow.csv`、`eligibility.jsonl`、`vocab.json`、`valid.jsonl`、`data_manifest.json` | 核对训练词表、源行、排除原因、合格分母和 SHA-256。 |
| `parity` | `hand_checks.json`、`parity.json`、`failure_index.csv`、`parts/` | 核对第 4 节 B 的全部条件。手工检查先失败时不得声称已比较 32 条。 |
| `valid` | `trace/reference.jsonl`、`trace/beam.jsonl`、`trace/outcomes.jsonl`、`valid_summary.json`、`baseline_valid.md`、`failure_index.csv`、`parts/` | 每个合格反应有且只有一个已完成 outcome，ID 和簇与清单一致。参考步和 beam 是一对多表，行数不要求与反应数相同。 |

这四类正式任务都检查 `manifest.json` 和 `COMPLETE`。后者是 JSON 标记，`manifest_sha256` 必须匹配清单实际字节，清单中 `outputs` 的每个摘要也须核对。`parts/` 是按反应保存的恢复分片，程序单独检查覆盖和分片内容。`failure_index.csv` 可能一条反应多行，不能按行数推断失败反应数。

**复核一个已完成任务。** 在获准服务器的包根目录和仍有效的对应授权下，把下面第一行替换为真实的运行 ID。若原作业授权已到期，使用另行获准的只读核查流程，不要为查结果擅改配置。此片段调用包内只读校验逻辑，不启动推理，不打印逐例内容。

```bash
RUN_ID='替换为本次输出的完整运行ID'
"$P1_PYTHON" -I -B - "$RUN_ID" <<'PY'
import json, re, sys
from pathlib import Path
root = Path.cwd().resolve()
rid = sys.argv[1]
if not re.fullmatch(r"(smoke|prepare|parity|valid)-[0-9a-f]{16}-[0-9]{3,6}", rid):
    raise SystemExit("请指定真实的 run_id")
if sys.platform != "linux" or (root / "runs").resolve() != root / "runs":
    raise SystemExit("仅在已授权的 Linux 服务器实际运行目录核对")
sys.path.insert(0, str(root))
from retroexp.artifacts import Journal, read_json, file_hash
from retroexp import runtime as rt
action, _, attempt = rid.split("-")
config = root / "configs/p1.server.json"
if config.resolve() != config:
    raise SystemExit("拒绝配置链接")
rt.validate_host(rt.read_policy(config.read_text()), action, rt._facts())
folder = root / "runs" / rid
meta = read_json(folder / "manifest.json")
job = Journal(root / "runs", action, meta["identity"], int(attempt))
if job.run_id != rid:
    raise SystemExit("配置摘要或尝试号不符")
result = job.verify()
print(json.dumps(dict(run_id=rid, state=result["state"],
                      manifest_sha256=file_hash(job.manifest), outputs=result["outputs"]), indent=2))
PY
```

此命令只证明清单和文件一致。回归结论仍看 `gate`，全量结果仍要和资格清单核对。不要执行手工补标记操作。

## 6. Agent 最后如何向用户汇报

**无论成功、受阻还是中断，都返回中文摘要。** 仅填已运行且有证据的项目，缺项写“未运行”或“尚未核验”。服务器保留原始数据、权重、逐例轨迹、完整日志和配置。只返回授权范围内的脱敏摘要、相对路径、运行 ID 和校验值。不要把含 SMILES 的 `parity.json`、路径明细、密钥或逐例预测直接贴到对话里。

```text
Graph2Edits P1 | 最后完成的步骤 = … | 当前状态 = …
环境与资源 | Python / PyTorch / CUDA / RDKit / GPU 型号及实际设备 = …
运行记录 | 各步骤命令、退出码、run_id、作业号或进程、UTC 起止时间 = …
输入 | 来源与固定提交、五项哈希核验、词表长度和哈希 = …
数据流 | train 和 valid 各自的原始数、合格数、排除原因、OOV、超长数 = …
32 条回归 | 实际完成数、手工检查、gate.passed、最大绝对误差、离散差异及原因 = …
全量 valid | 是否获准、是否完成、合格分母、Top-1/3/5/10 命中数与百分比 = …
异常 | 无完成路径、无效候选、重复、截断、不可重放、技术中断 = …
成本 | 新算/复用条数、墙钟秒、峰值显存、吞吐及计时范围 = …
证据 | 关键文件相对路径、manifest 和输出 SHA-256、完成标记核验情况 = …
下一步 | 已结束 / 缺少的授权或资源 / 失败位置与建议恢复命令 = …
```

- **只完成回归**时，写明“32 条通过，未运行全量 valid”或具体阻塞原因。不要报告全量 Top-k，不用公开成绩填空。
- **完成全量**时，从 `valid_summary.json` 读取 `count`、`hits.top1/top3/top5/top10` 和 `reactions_with`，每项百分比为 `100 × 命中数 / count`。不可重放数为 `count − reactions_with.replayable`。区分“有无效或重复候选的反应数”和“无效或重复候选槽位数”。注明 Bpub、未知反应类别、仅 valid、作者训练种子未知。
- **成本**取 `setup` 和 `costs`。峰值分配显存用 `peak_allocated_bytes / 1048576` 得到 MiB。`elapsed_seconds_including_shard_io` 含分片读写，新算与复用反应分列。续跑时间只对应当次启动，不把复用条数算作新算吞吐。
- **失败或缺权限**时，说明最后成功步骤、具体报错类别、已完成分片、最小缺项和恢复命令。各步写清授权边界。汇报后停止，不进入后续研究阶段。

## 7. 失败与续跑

- 退出码 0 表示当前命令成功，2 表示参数或前置条件被拒绝，3 表示工程验收被阻断。其他非零退出、超时或进程消失都须核对。`BLOCKED`、`FAILED`、`RUNNING` 和缺标记均不视作成功。若尚未创建运行目录，查终端报错。单条技术异常可查 `incident-*.json`。
- 先确认旧作业已经停止和续跑仍获授权。对中断的 `parity` 或 `valid`，在**原命令**上加 `--resume`，保留同一尝试号和依赖编号。校验失败、损坏或重复分片先报告，不自删、不选新样本。
- 若完整清单已写好但完成标记缺失，用原命令加 `--recover` 重验后修复。对仍标为 RUNNING 但已确认进程结束的 `prepare` 或 `smoke`，该选项只将旧尝试记为中断，随后经授权再用 `--attempt 2` 新建尝试。默认尝试号为 1。若用第二次准备结果，后续传 `--prepared-attempt 2`。若采用第二次回归，`valid` 另传 `--parity-attempt 2`。
- 遇到 SHA-256、词表顺序、设备或受限加载不符时，保留失败证据。不得替换权重或固定摘要、放宽容差、自动更改现有环境。
