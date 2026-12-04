# Token Packing API —— 微调语言模型的单训练端打包 API

微调时短样本右侧补齐会浪费算力。本服务用 FastAPI 实现一个**单训练端打包接口**：
生产端陆续提交编号唯一的 token ID 序列，服务端按轮次配置把样本整条打包、
用“填充位最少”的组合算法凑包，返回补齐后的训练张量（token、样本内位置、
块内因果掩码、下一 token 标签、损失掩码），训练端凭包号领取与确认。

- 技术栈：FastAPI + Pydantic v2 + asyncio（进程内状态，单容器/单进程即可）
- 交互文档：启动后打开 <http://localhost:8000/docs>（根路径 `/` 会自动跳转 `/docs`）
- 附端到端样例：`examples/demo_client.py`（仅标准库，含更正场景）、
  `examples/curl_walkthrough.sh`（主流程）、
  `examples/correction_walkthrough.sh`（成批更正两条点名主线）
- **分词更正（第二轮新增）**：`POST /rounds/{id}/samples/correct` 支持成批
  更正**仍待领**样本的 token 序列（样本编号 + 旧序列 + 新序列，同批编号唯一）；
  整批原子生效，失败逐条回报样本与原因；更正保留排位与已占名额并唤醒等待中的
  领包按新队列重判；已封包的查包/重领/原包号确认完全不受影响。

---

## 1. 需求实现对照

| 需求 | 实现位置 / 行为 |
| --- | --- |
| 开轮填包长，至多 256 | `POST /rounds` 的 `pack_len`，Pydantic 约束 `1..=256`，越界 422 |
| 期望最低 token 数 | `min_tokens`；当前最优组合真实 token ≥ 它时立即提前封包 |
| 领包最长等待时间 | `claim_wait_seconds`（秒，≥0）；既是凑包等新样本的预算，也是 claim 长轮询预算，到点用当前最优组合封包 |
| 未确认样本数上限 | `max_unconfirmed_samples`；未确认样本（待队列 + 唯一未确认包内）达限后，新提交返回 `409 unconfirmed_quota_exceeded` |
| 生产端陆续提交编号唯一的 token ID 序列，最后报送完 | `POST /rounds/{id}/samples`（`sample_id` 轮次内唯一，重复 409；不传则自动编号）；`POST /rounds/{id}/finish` |
| 分词有误时成批更正待领样本 token（第二轮） | `POST /rounds/{id}/samples/correct`：请求体 `{"corrections":[{sample_id, old_token_ids, new_token_ids}, ...]}`；兼容别名：路径 `/rounds/{id}/corrections`、`/rounds/{id}/samples/corrections`，批次键 `items`，条目字段别名 `id/old_tokens/new_tokens/old_seq/new_seq/old/new` |
| 同批编号互不重复 | 批内 `sample_id` 重复 → 整批 `409 correction_batch_rejected`，失败明细 `reason=duplicate_in_batch` |
| 更正写入三条件：目标都还待领、旧序列仍相符、新序列符合交样规则 | 轮次锁内一次性全量校验：目标不在队列 → `sample_not_queued`（附 `package_no`）/`sample_unknown`；旧序列逐 token 不符 → `old_sequence_mismatch`（回传当前序列）；新序列空/负数/非整数/超长 → `new_sequence_*` |
| 校验失败回报不符样本和原因，整批保留原状 | 任一失败即抛 `409 correction_batch_rejected`，`error.details.failures[]` 逐条含 `index/sample_id/reason/message` 与上下文，`applied=false`；临界区无写入，队列/名额不变（有 14 个专项测试 + 并发压测） |
| 更正保留样本排位和已占名额 | 在队列**原下标原位替换** `Sample`（`sample_id`、`seq` 不变）；样本数不变，`inflight_sample_count` 不变；回执含 `queue_position/seq/old_length/new_length` |
| 更正唤醒正在等样本的领包，按更正后队列重判封包 | 写入后 `cond.notify_all()`；等待中的 claim 回循环重新 `select_combo` 并重判 `min_tokens/满包/finish/时限`；实测 6 长度错序列更正为 30 长度后等待包立即按新序列封包，`wait_ms` 实测 1002（demo）/1202（curl 走查） |
| 查包和重领照常返回原包体，训练端仍凭原包号确认 | 更正只改待领队列；已封 `Package` 载荷不可变；`GET /packages/{no}` 与未确认期 `GET /claim` 重领均返回原包，`POST .../packages/{no}/ack` 原包号语义不变（实测目标先封包后整批退回，原包 1 查/领/ack 全正常） |
| 更正期间生产端可继续交样、训练端按原规则封包 | 校验+写入是锁内同步临界区（无 await 挂起），与 `add_sample`/claim 封包串行化但不长期占锁；专项测试 `test_correction_and_late_submission_reshape_waiting_package` 覆盖更正与晚到样本同包 |
| 样本整条入包，长度不超包长 | 提交时校验 `len(token_ids) <= pack_len`，超长 `422 sample_too_long`；更正新序列同样校验，超长在整批回报中为 `new_sequence_too_long`；打包从不拆分样本 |
| 样本数达限拒收 | 同上配额校验 |
| 每包纳入最早未领样本 | 选组合时强制包含队列队首（FIFO） |
| 封包时选填充位最少的组合 | 强制队首后，对其余样本做精确 0/1 子集和 DP（容量 `pack_len - head_len ≤ 255`），取可达最大总长度 = 最小填充 |
| 未达期望量时等新样本，等待期间照常接样 | claim 内基于 `asyncio.Condition` 等待；`POST samples` 随时入队并 `notify_all` |
| 满包、到时限或送完即发；达期望量可提前发 | 封包条件：`填充=0`（满包）/ `到达 deadline` / `finished` / `真实 token ≥ min_tokens` |
| 返回补齐 token ID | `token_ids`，长度恒为 `pack_len`，补齐位取 `pad_token_id`（默认 0，可开轮配置） |
| 样本内从零编号的位置 | `position_ids`：每条样本内部 `0..len-1` 重新计数；填充位为 0（已被掩码屏蔽） |
| 只允许看同一样本当前位置及前文的因果掩码 | `causal_mask[i][j] ∈ {0,1}`，1 当且仅当 `j` 与 `i` 同一样本且 `j ≤ i`；填充行/列全 0 |
| 同一样本下一 token 标签 | `labels[i] = token_ids[i+1]`（同样本内对齐）；样本末 token 与填充位为 `-100` |
| 末 token 和填充位不计损失，填充位全屏蔽 | `loss_mask` 仅在“非末 token 的真实位置”为 1；`labels` 忽略位为 `-100`；掩码屏蔽填充 |
| 另报填充位数和等包耗时 | `padding_count`、`wait_ms`（本次凑包从领包到封包的毫秒数；重领时回传原包值） |
| 只留一个未确认包 | 每轮 `claim_lock` + `outstanding` 单槽；有未确认包时 claim 直接返回原包 |
| 重领原包 | 重复 `GET /claim` 返回同一 `package_no`/同一载荷，`replayed=true`，`reclaim_count` 递增 |
| 凭包号确认才释放名额 | `POST /rounds/{id}/packages/{package_no}/ack`；只有确认号等于当前 outstanding 包才清槽并释放该包样本配额 |
| 重复确认不推进 | 对已确认/历史包的 ack 返回 `duplicate=true, advanced=false`，幂等，不重复释放、不动当前新包、不推进包号 |
| 无样本时区分暂空和已结束 | 进行中且等满窗口无样本：`HTTP 200 {"status":"empty",...}`；finish 且队列排空、无未确认包：`HTTP 410 {"status":"ended",...}` |
| 附样例 | `examples/demo_client.py`（零依赖端到端样例，含更正唤醒/退回/不符三组检查，实测 95 项 ✅）、`examples/curl_walkthrough.sh`（主流程）、`examples/correction_walkthrough.sh`（更正走查，18 项断言） |
| Docker Compose 启动，从 /docs 操作 | `Dockerfile` + `docker-compose.yml`，启动后访问 `/docs`；新增更正接口在 **samples** 分组下，OpenAPI 含 `CorrectionBatchIn/SampleCorrectionIn/CorrectionBatchOut/CorrectionItemOut` 四个 schema |
| 自测晚到和重领 | `tests/test_api.py` 中 `test_late_arrival_*`、`test_happy_path_...`、`test_concurrent_claims_...` 等 14 个用例；`tests/test_correction.py` 14 个更正专项用例（含更正唤醒领包、目标先封包整批退回、别名兼容）；`tests/test_packing.py` 7 个算法用例，**合计 35 个用例全部通过** |

---

## 2. 目录结构

```
/workspace
├── app/
│   ├── main.py        # FastAPI 路由、异常映射、OpenAPI 元数据（含更正路由）
│   ├── models.py      # Pydantic 请求/响应模型与字段约束（含更正批次模型）
│   ├── store.py       # 轮次状态机、asyncio 编排、配额、重领/确认、成批更正原子写入
│   └── packing.py     # 选样 DP、补齐、位置/因果掩码/标签构造（纯函数）
├── tests/
│   ├── test_packing.py     # 选样算法与张量约定单测（7 个）
│   ├── test_api.py         # HTTP 端到端/并发/晚到/重领/配额/空结束（14 个）
│   └── test_correction.py  # 成批更正：原子性/排位名额/唤醒/整批退回/别名（14 个）
├── examples/
│   ├── demo_client.py            # 零依赖端到端样例（含更正三组场景，95 项检查）
│   ├── curl_walkthrough.sh       # curl 全流程脚本（主流程）
│   └── correction_walkthrough.sh # curl 更正专项走查（唤醒 + 整批退回 + 旧序列不符）
├── scripts/
│   └── run_selftest.sh    # pytest + 起服务 + 跑样例 的一键自测
├── Dockerfile
├── docker-compose.yml
├── requirements.txt       # 运行依赖（与实测版本对齐）
├── requirements-dev.txt   # 测试依赖（pytest、httpx）
├── TEST_REPORT.md         # 交付实测记录与原始证据摘要（含第二轮更正实测）
└── README.md
```

---

## 3. 快速启动

### 方式 A：Docker Compose（题目指定方式）

```bash
# 在 /workspace 下
docker compose up --build -d      # 旧版 Docker 可用：docker-compose up --build -d
docker compose ps                  # 健康检查通过后
# 浏览器打开
open http://localhost:8000/docs   # 或直接访问 http://localhost:8000/docs
docker compose logs -f packing-api
docker compose down                # 停止
```

容器内服务监听 `0.0.0.0:8000`，Compose 已映射 `8000:8000` 并配置
`/healthz` 健康检查。状态全部在进程内存，`down` 后数据清空（符合单训练端
短期打包场景；持久化见“待补事项”）。

### 方式 B：本地虚拟环境运行

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> 本交付的自测环境为 Python 3.11.2 + fastapi 0.115.6 + uvicorn 0.34.0 +
> pydantic 2.14.4，详见 `TEST_REPORT.md`。

### 跑样例

```bash
# 先启动服务，然后：
python3 examples/demo_client.py http://127.0.0.1:8000
# 或：
bash examples/curl_walkthrough.sh
# 更正专项走查（唤醒领包 / 目标先封包整批退回 / 旧序列不符）：
BASE=http://127.0.0.1:8000 bash examples/correction_walkthrough.sh
# 一键自测（自动跑 pytest、起临时服务、跑样例）：
PYTHON=python3 bash scripts/run_selftest.sh
```

---

## 4. 从 /docs 操作的标准流程

1. 打开 `http://localhost:8000/docs`，找到 **rounds** 分组的
   `POST /rounds`，点 “Try it out”，填入开轮参数后 Execute，记下 `round_id`。
2. 在 **samples** 分组用 `POST /rounds/{round_id}/samples` 逐条提交样本
   （`sample_id` 唯一、`token_ids` 为非负整数、长度 ≤ `pack_len`）。
   生产端可并发/陆续提交；想模拟“最后报送完”，调用
   `POST /rounds/{round_id}/finish`。
3. 发现分词有误时，在 **samples** 分组调用
   `POST /rounds/{round_id}/samples/correct` 成批更正：每条填
   `sample_id`、`old_token_ids`（当前旧序列，须逐 token 相符）、
   `new_token_ids`（新序列，须符合交样规则），同批编号不重复。
   - 全部目标仍待领、旧序列相符、新序列合法 → `200` 返回每条的
     `seq/queue_position/old_length/new_length`，队列排位与名额不变，
     等待中的 claim 立即被唤醒并按新队列重判封包；
   - 任一条件不满足 → `409 correction_batch_rejected`，展开
     `error.details.failures` 可看到每个不符样本的 `reason`
     （`sample_not_queued`/`sample_unknown`/`old_sequence_mismatch`/
     `duplicate_in_batch`/`new_sequence_too_long` 等）与上下文，
     整批不生效，按原因修正后整批重提即可。
4. 在 **packages** 分组调用 `GET /rounds/{round_id}/claim` 领包：
   - 返回完整包体（含 `token_ids / position_ids / causal_mask / labels /
     loss_mask / padding_count / wait_ms`）即成功；
   - 返回 `status:"empty"` 说明暂时没样本，稍后再领；
   - 返回 410 `status:"ended"` 说明本轮结束，应停止领取。
5. 训练端用完该包后，调用
   `POST /rounds/{round_id}/packages/{package_no}/ack` 凭包号确认。
   若上一包未确认就再次 claim，会拿到同一个原包（`replayed:true`），
   直接用即可，不要重复训练/重复确认。更正只作用于待领队列，
   **已封包的包体不会被更正改写**，查包/重领/确认一律以原包号为准。
6. 重复 ack 同一包号是安全的幂等操作（`duplicate:true`，不推进）。
7. 可用 `GET /rounds/{round_id}` 查看队列、未确认包号、未确认样本计数等状态
   （更正后 `queued_token_count` 会反映新序列长度，样本计数不变）。

---

## 5. API 参考

### 5.1 `POST /rounds` —— 开轮

请求体：

| 字段 | 类型 | 必填 | 约束 / 默认 | 说明 |
| --- | --- | --- | --- | --- |
| `pack_len` | int | 是 | `1..256` | 每包补齐后的固定长度 |
| `min_tokens` | int | 是 | `≥1` | 期望最低真实 token 数；达到即可提前封包 |
| `claim_wait_seconds` | float | 是 | `0..3600` | 凑包/领包最长等待秒数，`0` 为不等待 |
| `max_unconfirmed_samples` | int | 是 | `≥1` | 未确认样本数上限（背压配额） |
| `pad_token_id` | int | 否 | 默认 `0`，`≥0` | 补齐 token ID |
| `round_id` | string | 否 | ≤128 | 自定义轮次 ID；重复用返回 409；不传自动生成 |
| `name` | string | 否 | ≤256 | 备注 |

```bash
curl -X POST http://localhost:8000/rounds -H 'Content-Type: application/json' -d '{
  "pack_len": 64,
  "min_tokens": 32,
  "claim_wait_seconds": 3.0,
  "max_unconfirmed_samples": 16
}'
```

### 5.2 `POST /rounds/{round_id}/samples` —— 提交样本

```json
{ "sample_id": "s-0001", "token_ids": [101, 102, 103, 104, 105, 106] }
```

- `sample_id` 可传字符串或整数（服务端归一为字符串）；省略时分配 `auto-<序号>`。
- 成功 `200`：`{"status":"accepted","sample_id":...,"seq":N,"length":L,
  "queued_samples":...,"inflight_sample_count":...,"max_unconfirmed_samples":...}`。
- 错误：`404 round_not_found`、`409 duplicate_sample_id`、
  `409 round_finished`（finish 后提交）、`409 unconfirmed_quota_exceeded`、
  `422 sample_too_long`、`422`（参数/类型校验）。

### 5.3 `POST /rounds/{round_id}/samples/correct` —— 成批更正待领样本 token（第二轮新增）

请求体：

```json
{
  "corrections": [
    {
      "sample_id": "s-0001",
      "old_token_ids": [101, 102, 103, 104, 105, 106],
      "new_token_ids": [101, 102, 103, 104, 205, 106]
    },
    {
      "sample_id": "s-0002",
      "old_token_ids": [201, 202, 203],
      "new_token_ids": [201, 202, 203, 204]
    }
  ]
}
```

字段规则与语义：

- `corrections`：至少 1 条；每条含 `sample_id`（字符串/整数均可，归一为字符串，
  须与提交编号一致）、`old_token_ids`（非空非负整数序列）、
  `new_token_ids`（同交样规则：非空、非负整数、长度 ≤ 开轮 `pack_len`）。
- **同批 `sample_id` 互不重复**；重复条目作为失败项 `duplicate_in_batch` 回报。
- 服务端在轮次锁内对整批做一次性校验，全部满足才写入：
  1. 每个目标都仍在待领队列（已封包 → `sample_not_queued`，附 `package_no`
     与 `package_id`；编号从未出现 → `sample_unknown`）；
  2. `old_token_ids` 与当前在队序列逐 token 相等（不符 →
     `old_sequence_mismatch`，详情回传 `current_token_ids`）；
  3. `new_token_ids` 符合交样规则（`new_sequence_empty /
     new_sequence_not_integer / new_sequence_negative / new_sequence_too_long`）。
- **原子性**：任一失败返回 `409`，错误体 `error.code =
  "correction_batch_rejected"`，`error.details` 为
  `{round_id, correction_count, applied:false, failure_count, failures:[...]}`，
  每条 failure 含 `index/sample_id/reason/message` 及上下文；
  此时不写入任何一条，队列顺序、seq、计数与名额完全不变。
- **成功**返回 `200 CorrectionBatchOut`：

```json
{
  "status": "corrected",
  "round_id": "r-demo",
  "applied": true,
  "correction_count": 2,
  "corrections": [
    {"sample_id": "s-0001", "seq": 1, "queue_position": 0, "old_length": 6, "new_length": 6},
    {"sample_id": "s-0002", "seq": 2, "queue_position": 1, "old_length": 3, "new_length": 4}
  ],
  "queued_samples": 2,
  "queued_token_count": 10,
  "inflight_sample_count": 2,
  "max_unconfirmed_samples": 16
}
```

- 写入采用队列**原下标原位替换**：`queue_position` 即更正前后的队列排位
  （0 起），`seq` 为提交时序号，均不变；样本数不变所以
  `inflight_sample_count`（已占名额）不变。
- 写入后服务端 `notify_all` 唤醒所有正在 `GET /claim` 凑包等待的请求；
  它们回到选样循环后用**更正后的队列**重新做 DP 选组合与封包判定
  （`min_tokens` / 满包 / finish / 时限）。
- 更正不影响任何已封包：`GET /rounds/{id}/packages/{no}` 与未确认期
  `GET /claim` 重领仍返回原包体（含原 `token_ids`），训练端仍按原
  `package_no` 调 ack。
- 兼容别名：路径 `POST /rounds/{id}/corrections` 与
  `POST /rounds/{id}/samples/corrections`（同一处理逻辑，不在 OpenAPI 中
  重复展示，但已注册并经测试/实测）；请求体批次键也接受 `items`；
  条目字段在主契约 `sample_id/old_token_ids/new_token_ids` 之外，
  还宽容接受 `id`、`old_tokens/new_tokens`、`old_seq/new_seq`、`old/new`
  命名（主契约与 /docs 示例不变）。
- 其他状态码：`404 round_not_found`；请求结构/字段约束不合法（空批次、
  缺字段、负 token、错误类型）为 FastAPI/Pydantic `422`，与提交样本一致。

### 5.4 `POST /rounds/{round_id}/finish` —— 报送完成

幂等；置 `finished=true` 并唤醒等待中的 claim。此后提交样本被拒；
若队列还有样本，下一次 claim 会“送完即发”（不再等待期望量）。

### 5.5 `GET /rounds/{round_id}/claim` —— 领包 / 重领

三种结果：

1. **`200` 包体 `PackageOut`**：正常领包或重领原包（重领时 `replayed=true`）。
2. **`200 {"status":"empty","code":"ROUND_TEMPORARILY_EMPTY",
   "waited_ms":...,"round_id":...}`**：轮次进行中，但整个等待窗口内
   队列始终为空——“暂空”，客户端应退避后重试。
3. **`410 {"status":"ended","code":"ROUND_ENDED",
   "package_count":N,"acked_count":M}`**：已 finish、队列空且无未确认包
   ——“已结束”，客户端停止。

封包时序：claim 开始即记录 deadline=`now + claim_wait_seconds`；
先做一次最优组合选择，若不满足封包条件则在 Condition 上等待新样本
（每次被唤醒都重新选组合），直到满足任一封包条件。`wait_ms` 即该窗口耗时。

### 5.6 `POST /rounds/{round_id}/packages/{package_no}/ack` —— 确认包

- 确认号 == 当前唯一未确认包号：`200 {"duplicate":false,"advanced":true,
  "released_sample_count":K,"inflight_sample_count":...,"outstanding_package_no":null}`，
  清空未确认槽、释放 K 个样本的配额。
- 包号不存在：`404 package_not_found`。
- 对已确认包（或任何历史包）重复确认：`200 {"duplicate":true,"advanced":false,
  "released_sample_count":0,...}`，**不**清除可能存在的更新的未确认包。
- 另有请求体别名 `POST /rounds/{round_id}/ack`，body 为
  `{"package_no": 1}`，行为相同。

### 5.7 查询类

- `GET /rounds`：全部轮次摘要。
- `GET /rounds/{round_id}`：单轮状态（计数、`outstanding_package_no` 等）。
- `GET /rounds/{round_id}/packages/{package_no}`：按包号查看已封包内容
  （重领的官方路径仍是 `GET /claim`）。
- `GET /healthz`：健康检查；`GET /docs`：Swagger UI；`/openapi.json`：schema。

### 5.8 统一错误体

```json
{ "error": { "code": "unconfirmed_quota_exceeded",
            "message": "……", "details": { "limit": 16, "current_inflight": 16 } } }
```

---

## 6. 打包张量约定（训练侧对接）

一个包的长度恒为 `pack_len`。以两条样本 `A=[10,11,12]`、`B=[20,21]`、
`pack_len=8`、`pad_token_id=0` 为例：

```text
token_ids    = [10,11,12, 20,21, 0,0,0]
position_ids = [ 0, 1, 2,  0, 1, 0,0,0]      # 每条样本内部从 0 重新编号
loss_mask    = [ 1, 1, 0,  1, 0, 0,0,0]      # 仅非末 token 的真实位置
labels       = [11,12,-100,21,-100,-100,-100,-100]
padding_count = 3
```

`causal_mask`（8×8，行=查询位置，列=键位置）的结构：

```text
row 0 (A pos0): 1 0 0 0 0 0 0 0
row 1 (A pos1): 1 1 0 0 0 0 0 0
row 2 (A pos2): 1 1 1 0 0 0 0 0      # A 末 token 仍可看 A 全文
row 3 (B pos0): 0 0 0 1 0 0 0 0      # 块间互不可见
row 4 (B pos1): 0 0 0 1 1 0 0 0
row 5..7 (pad): 0 0 0 0 0 0 0 0      # 填充查询行全屏蔽
```

要点：

- 掩码是**按样本分段的块内因果掩码**（block-causal），不是全局因果掩码；
  这正是“只允许看同一样本当前位置及前文”。
- 填充位在注意力中既不能作为查询（行全 0）也不能作为键（列全 0）。
- `labels[i]` 已与位置 `i` 对齐为“同一样本的下一 token”；训练时直接
  对 `loss_mask==1` 的位置算交叉熵即可（或用 `labels != -100`）。
  若你的训练框架要求内部 shift，可自行取
  `logits[:, :-1]` 对 `labels[:, 1:]` 之外的约定——本服务采用
  “label 与当前位置对齐”的直观约定，并在 `loss_mask` 中给出权威损失位。
- `causal_mask` 以稠密 0/1 JSON 数组返回；`pack_len ≤ 256` 时单包最大
  约 65536 个整数，体积可接受。需要 bool/稀疏格式可在待补事项中扩展。

### 选包算法

```
强制组合 = [队列最早样本 head]
剩余容量 C = pack_len - len(head)
对队列其余样本做 0/1 子集和 DP：dp[c] = 能否/用哪些候选精确凑出长度 c
取最大的可达 c*，对应组合即“总真实 token 最大 ⇔ 填充位最少”
最终包 = [head] + DP 选中候选（按原队列顺序拼接）
```

这是**精确**最优（在“必须含队首”的约束下），不是贪心。单测中构造了
贪心会选错的反例（`L=10`、head=2、候选 6/4/3：最优为 4+3，填充 1；
按序贪心选 6，填充 2）。

---

## 7. 并发与一致性模型

- 单 uvicorn 进程 + asyncio；每个轮次有：
  - `lock`（`asyncio.Lock`，同时作为 `Condition` 的底层锁）保护队列/包状态；
  - `claim_lock` 串行化领包编排，保证两个并发 claim 不会各封一包；
  - `Condition` 让凑包等待可被新样本/finish 唤醒。
- “未确认包”单槽 `Round.outstanding`：封包即交付并占用该槽，ack 才清空。
- 配额计数 `inflight = len(queue) + len(outstanding.samples)`，
  即“已提交但尚未被包级确认”的全部样本；ack 按包号整包释放。
- 重复 ack、错误包号、ack 旧包但已有新包等场景均有测试覆盖
  （`test_historical_duplicate_ack_must_not_clear_new_outstanding`）。
- 客户端断开会取消正在等待的 claim，不会留下半成品包；未封包的样本仍在队列。
- **成批更正的一致性**：`correct_samples` 在同一把 `lock` 内完成
  “批内去重检查 → 逐条状态/旧序列/新序列校验 → 原位写入 → `notify_all`”，
  临界区全部是同步操作、无 await 挂起点，因此与并发提交、领包封包、ack
  完全串行化：要么整批可见（且等待中的 claim 被唤醒重判），要么一条都不改。
  更正不触碰 `packages`/`outstanding`，故已交付包的原包体与原包号确认
  路径不受影响；20 个并发互斥更正批次与 10 个并发冲突批次的压测
  （`/tmp/work/stress_correct.py`，实测见 TEST_REPORT）未出现丢失更新或部分写入。

---

## 8. 自测结果（摘要，完整见 `TEST_REPORT.md`）

- `pytest tests/ -q`：**35 passed**（算法 7 + 主 API 14 + 更正专项 14）。
  第一轮基线 21 个用例全部保持通过；第二轮新增 `tests/test_correction.py`，
  明确包含任务点名的两条实测主线的自动化版本：
  - `test_correction_wakes_waiting_claim_and_seals_corrected_sequence`：
    claim 等待 0.5s 时把长度 6 的旧序列更正为长度 30（`min_tokens=30`），
    等待中的 claim 被唤醒并封出 `[7]*30 + [0,0]` 的新包，`wait_ms≥350`；
  - `test_target_sealed_first_causes_whole_batch_rollback`：满长目标先封入
    包 1，再提交含该目标与另一条合法待领样本的批次 → 409
    `sample_not_queued/package_no=1`，原包查/领/ack 正常，另一条样本在
    包 2 中仍是旧序列；
  - 其余 12 个用例覆盖成功路径排位/seq/名额保留、等长更正、旧序列不符原子保持、
    编号未知、批内重复、新序列超长、轮次 404、未确认包期间更正其他样本、
    别名路径/`items` 键/短字段名、422 结构校验、更正与晚到提交共存。
  - 第一轮既有的晚到样本、更优填充、并发 claim、重领、幂等 ack、配额、
    暂空/结束、finish 即发等用例仍全部通过（最终一键脚本实测基线晚到包
    `wait_ms=802.0`，与首轮 801 的证据一致）。
- 真实 uvicorn（与 Dockerfile CMD 相同的启动命令，最终代码）+ 扩展后的
  `examples/demo_client.py`：**95 项 `✅` 检查全部通过、0 失败、退出码 0**；
  一键脚本 `PORT=8015 PYTHON=python3 bash scripts/run_selftest.sh`
  复跑同样 exit 0、`35 passed`（日志 `/tmp/selftest-final.log`）。
  其中更正唤醒场景实测 `wait_ms=1002.0`、封包 `token_ids=[201]*30+[0,0]`；
  整批退回场景实测 HTTP 409 且 `failures[0]` 精确为
  `corr-sealed/sample_not_queued/package_no=1`，包 2 中
  `corr-queued` 仍为 `[9,9,0,...]`。
- `BASE=http://127.0.0.1:8000 bash examples/correction_walkthrough.sh`
  （最终代码复跑）：**18 项断言全部 ✅、exit 0**（输出 `/tmp/correction-walk-final.log`）；
  唤醒场景实测轮次 `corr-wake-1796349139`、`wait_ms=1202.0`（脚本 sleep 1.2s）；
  退回场景轮次 `corr-rollback-1796349139` 的 409 体逐字段断言通过，
  包 2 `token_ids=[9,9,0,0,0,0,0,0]`；旧序列不符场景同样通过。
  别名路径与短字段名另在真实服务上 curl 冒烟通过（终态封包
  `[5,6,7,0,0,0,0,0]`）。
- 并发压测（`/tmp/work/stress_correct.py`，打真实服务）：20 个线程对互不
  相交样本并发单条更正，`20/20` 返回 200，最终 `queued_token_count=40`
  （每条新长 2）、`inflight=20`；10 个并发“含陈旧旧序列 + 合法条目”的
  混合批次 `10/10` 返回 409，轮次 token 总数不变（无部分写入）。
- 第一轮的真实 HTTP 证据仍然有效：晚到包 `wait_ms=801.0, padding_count=0`
  并打印 24×24 块内因果掩码；`curl_walkthrough.sh` 全流程 exit 0
  （到时限封包 `wait_ms=3000.0, padding=18`、重领 `replayed=true`、
  空响应 `waited_ms=3000`、结束 410）。
- `/docs` 返回 200（Swagger UI 标题为中文服务名），`/openapi.json`
  200（22291 字节）含 **10 个 schema 内路径、14 个 schema**（新增 4 个
  更正模型；两个更正别名路径按设计 `include_in_schema=False` 但可路由并经测试）；
  `docker-compose.yml` 通过 PyYAML 结构校验（服务/端口/健康检查齐备）。

复现：

```bash
# 安装测试依赖后
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
# 或一键：
PYTHON=python3 bash scripts/run_selftest.sh
```

---

## 9. 待补事项 / 已知限制（交付时如实说明）

1. **Docker 镜像未在本沙箱实际构建/启动**：本轮环境同样没有 `docker`/
   `docker-compose`/`podman` 二进制、没有 `/var/run/docker.sock`、无 root/sudo
   且非特权用户命名空间被禁（`unshare -U` → Operation not permitted，
   `CapEff=0`），无法运行 dockerd 或 rootless 容器。已做的等价验证：
   `docker-compose.yml` 通过 PyYAML 结构校验；以与 `Dockerfile` CMD
   **完全相同**的命令 `python3 -m uvicorn app.main:app --host 0.0.0.0
   --port 8000`（本轮实测用 `127.0.0.1:8000`）启动服务并完成全部
   `/docs`、OpenAPI、pytest、demo 与更正走查实测。在装有 Docker 的机器上
   `docker compose up --build -d` 即可按题目方式启动并打开
   <http://localhost:8000/docs>（首次构建需访问 PyPI 与 Docker Hub 拉取
   `python:3.11-slim`；本轮已确认 PyPI 与 registry-1.docker.io 网络可达）。
2. **纯内存存储、单进程**：轮次/包/更正状态不持久化，容器重启或多副本会丢状态，
   也不支持多 worker 共享。题目定位是“单训练端打包 API”，单容器足够；
   若要生产高可用，需把轮次状态迁到 Redis/Postgres 并用分布式锁/队列。
3. **选包 DP 复杂度**：每次封包 O(候选数 × pack_len)，`pack_len≤256`
   且测试/样例规模下很快；若单轮积压数万样本且频繁封包，可加
   bitset 可达性 + 父指针重构、候选窗口或按长度分桶优化。
4. **`min_tokens` 未强制 ≤ `pack_len`**：允许配置成大于包长
   （此时永远无法靠“达期望量”提前封包，只能到时限/finish 封包），
   这是刻意保留的宽松行为（题目只对包长给出 ≤256 的硬约束）；
   如希望开轮即报错，可在 `RoundCreate` 加跨字段校验。
5. **运维面未加**：尚无鉴权/API Key、速率限制、Prometheus 指标、
   结构化日志与轮次 TTL 清理；长期运行的轮次字典需要回收策略。
6. **掩码格式**：当前返回稠密 0/1 二维数组；若训练端需要，可再提供
   bool 矩阵、`(row,col)` 稀疏坐标或仅返回 `samples` 分段边界由客户端构造。
7. **更正能力的边界（本轮刻意的语义）**：
   - 更正只作用于**仍在待领队列**的样本；已封包（含唯一未确认包与历史包）
     的包体不可变——这是“查包/重领返回原包体、凭原包号确认”的前提；
     若分词错误发生在已封包之后，需要训练端按原包号 ack 后，由生产端
     在新轮次或新样本中修正（当前不提供已封包改写/重封 API）。
   - 更正不保留历史版本与审计日志（旧序列仅在失败响应中回显用于核对）；
     如需审计可另加更正事件流。
   - 批次条目数未设硬上限（受 `max_unconfirmed_samples` 与请求体大小约束）；
     超大批次建议生产端按数百条分批，每批仍是原子事务。
   - 入口对 token 的类型约束与 `POST /samples` 完全一致：JSON `true`
     会被 Pydantic 按宽松 int 规则归一为 `1`（既有行为，非本轮引入）。
8. 未提交 git commit（按约定仅在用户明确要求时提交）；全部改动在工作区，
   可随时 `git add` / `git commit`（提交信息需带规定的 Co-Authored-By 行）。
