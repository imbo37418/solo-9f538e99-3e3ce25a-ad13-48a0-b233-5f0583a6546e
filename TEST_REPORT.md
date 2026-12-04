# 交付自测报告（TEST_REPORT）

- 日期：2026-12-03（首轮基线，环境时间）；**2026-12-04 追加第二轮“成批 token 更正”实测，见文末第 5–9 节**
- 工作区：`/workspace`（git 仓库，分支 `main`，交付时工作区为新增文件，未提交 commit）
- 被测对象：FastAPI 打包 API（`app/`）+ 样例（`examples/`）+ 测试（`tests/`）

## 1. 测试环境

| 项 | 实际情况 |
| --- | --- |
| OS | Linux 7.0.0-31-generic（x86_64），非 root 用户 `node` |
| Python | 系统 `/usr/bin/python3` = 3.11.2（无 pip/ensurepip）；另用 uv 0.13.12 建虚拟环境 `/tmp/packvenv` |
| 关键依赖（实测安装并测试通过） | fastapi 0.115.6、uvicorn 0.34.0（standard extras）、pydantic 2.14.4、starlette 0.41.3、pytest 8.3.4、httpx 0.28.1 |
| Docker | 本沙箱**无 docker/podman 二进制、无 daemon、无 sudo**，因此未实际 `docker compose build/up`；`docker-compose.yml` 已用 PyYAML 做结构校验，启动命令与 Dockerfile CMD 一致并已用 uvicorn 实测 |
| 网络 | 可访问 PyPI（curl HEAD https://pypi.org/simple/ → HTTP/2 200） |

依赖版本已对齐写入 `requirements.txt`（fastapi==0.115.6 / uvicorn[standard]==0.34.0 / pydantic==2.14.4）。

## 2. 自动化测试

命令：

```bash
/tmp/packvenv/bin/python -m pytest tests/ -v
```

结果：**21 passed, 1 warning in ~2.5s**（warning 仅为 Starlette TestClient 内部
anyio 别名的 DeprecationWarning，与本项目代码无关）。

用例清单（全部 PASSED）：

```
tests/test_api.py::test_create_round_validation                                    PASSED
tests/test_api.py::test_round_not_found                                             PASSED
tests/test_api.py::test_happy_path_reclaim_ack_idempotent_empty_ended              PASSED
tests/test_api.py::test_ack_unknown_package_404                                     PASSED
tests/test_api.py::test_historical_duplicate_ack_must_not_clear_new_outstanding     PASSED
tests/test_api.py::test_duplicate_sample_id_rejected                                PASSED
tests/test_api.py::test_sample_longer_than_pack_rejected_but_boundary_accepted      PASSED
tests/test_api.py::test_unconfirmed_quota_rejects_and_ack_releases                  PASSED
tests/test_api.py::test_submit_after_finish_rejected                               PASSED
tests/test_api.py::test_finish_flushes_partial_package_below_min                    PASSED
tests/test_api.py::test_get_package_by_number                                      PASSED
tests/test_api.py::test_concurrent_claims_return_same_package                      PASSED
tests/test_api.py::test_late_arrival_sample_included_in_waiting_package            PASSED   ← 晚到
tests/test_api.py::test_late_sample_that_improves_fill_is_chosen_over_earlier_alternatives PASSED
tests/test_packing.py::test_select_forces_head_and_minimizes_padding               PASSED
tests/test_packing.py::test_select_beats_greedy_first_fit                          PASSED
tests/test_packing.py::test_select_head_fills_whole_pack                           PASSED
tests/test_packing.py::test_select_preserves_queue_order                           PASSED
tests/test_packing.py::test_build_single_sample_mask_positions_labels              PASSED
tests/test_packing.py::test_build_two_samples_are_block_causal_and_independent      PASSED
tests/test_packing.py::test_mask_is_symmetric_invariant_for_demo_check              PASSED
======================== 21 passed, 1 warning in 2.54s =========================
```

自测过程中发现并修复的真实缺陷：

1. 初版在 `asyncio.Condition.wait(timeout=...)` 上传了 `timeout` 关键字——
   asyncio 版 `Condition.wait()` 不支持超时参数（与 threading 版不同），
   导致所有需要等待的 claim 抛 `TypeError`（首轮 5 failed / 16 passed）。
   修复为 `await asyncio.wait_for(cond.wait(), timeout=remaining)` 并捕获
   `asyncio.TimeoutError` 回到主循环重选/判定 deadline；修复后 21/21 通过。
2. 重构 `Package` 响应字段时曾引用不存在的 `self._pack_len`（且
   `dict.get` 默认值会提前求值），改为显式 `pack_len/pad_token_id` 字段。

静态检查：`python -m compileall app examples tests scripts` 退出码 0。

## 3. 真实 HTTP 端到端实测

### 3.1 一键自测脚本

`PYTHON=/tmp/packvenv/bin/python PORT=8011 bash scripts/run_selftest.sh`
（脚本依次执行 pytest → 后台启动 uvicorn → 运行 `examples/demo_client.py`，
结束自动关停服务）。整脚本退出码 0，样例输出末尾：

```
============================================================================
样例运行结果
============================================================================
✅ 全部检查通过：晚到并入包、重领原包、幂等确认、配额拒收、
   最小填充组合、finish 即发、暂空/结束区分均符合预期。
==> 自测全部完成
```

### 3.2 晚到 + 重领关键实测输出（真实服务，端口 8011/8013 各跑过）

主轮次配置 `pack_len=24, min_tokens=18, claim_wait_seconds=3`：
先提交长度 6 的 `demo-001`、长度 8 的 `demo-002`（当前最优合计 14 < 18，
claim 进入等待）；客户端线程在 **0.8s** 后提交长度 10 的晚到样本
`demo-late`。服务端实际返回：

```
包号=1 package_id=demo-main-1796287878-p0001
入选样本顺序=['demo-001', 'demo-002', 'demo-late']
token_ids=[101..106, 201..208, 301..310]            # 24 个，无补齐
position_ids=[0..5, 0..7, 0..9]                      # 每样本内从 0 编号
labels=[102,103,104,105,106,-100, 202..208,-100, 302..310,-100]
loss_mask=[1,1,1,1,1,0, 1,1,1,1,1,1,1,0, 1,1,...,1,0]
填充位数 padding_count=0，等包耗时 wait_ms=801.0
```

打印的 24×24 掩码为三个对角块（`#` 可见、`.` 屏蔽），与块内因果约定一致。

随后实测：

```
✅ 未确认期间再次 claim -> replayed=True
✅ 重领返回同一包号 / 重领内容与原包完全一致
✅ 凭包号 1 首次确认推进，释放 3 个样本名额；确认后 inflight=0
✅ 重复确认返回 duplicate=True 且不推进、不重复释放
```

### 3.3 最小填充组合实测

队列含长度 5/9/7/4 四个样本，`pack_len=24`，队首 5 强制：

```
包 2 入选=['demo-010'(5), 'demo-011'(9), 'demo-012'(7)]，padding_count=3
（DP 在剩余容量 19 内选 9+7=16，合计 21；长度 4 的 demo-013 落选留队，
  GET /rounds 确认 queued_samples=1, queued_token_count=4）
```

### 3.4 送完即发 + 结束信号

finish 后队列剩 `demo-013(4)+demo-020(3)`，claim 立即返回包 3
（`padding_count=17`），ack 后：

```
GET /claim -> HTTP 410
{"status":"ended","code":"ROUND_ENDED","package_count":3,"acked_count":3}
```

独立空轮次（`claim_wait_seconds=0.6`）无样本领取：

```
GET /claim -> HTTP 200 {"status":"empty","code":"ROUND_TEMPORARILY_EMPTY",
                        "waited_ms":600.0,...}   # 实测 elapsed>=0.5s
POST /finish 后 GET /claim -> HTTP 410 status=ended
```

配额轮次（`max_unconfirmed_samples=1`）：第 2 条提交实测
`HTTP 409 error.code=unconfirmed_quota_exceeded`，ack 释放后第 2 条可提交。

### 3.5 curl 走查脚本

`BASE=http://127.0.0.1:8012 PY=/tmp/packvenv/bin/python bash examples/curl_walkthrough.sh`
→ `exit=0`（完整日志 `/tmp/curl-walk.log`）。关键行：

```
==> 3 领包（两条样本 6+8=14 < min_tokens=20，无晚到）
  -> 封包 wait_ms=3000.0 padding=18（到时限封包）
==> 4 重领：package_no= 1 replayed= True padding= 18 wait_ms= 3000.0
==> 5 ack：{"duplicate":false,"advanced":true,"released_sample_count":2,"inflight_sample_count":0}
==> 6 重复 ack：{"duplicate":true,"advanced":false,"released_sample_count":0,...}
==> 7 空领：HTTP 200 {"status":"empty",...,"waited_ms":3000.0,...}
==> 8 finish 后领：HTTP 410 {"status":"ended",...,"package_count":1,"acked_count":1}
```

### 3.6 /docs 与 OpenAPI

后台 uvicorn（与 Dockerfile CMD 相同的 `uvicorn app.main:app --host ... --port ...`）：

```
GET /healthz        -> 200 {"status":"ok"}
GET /docs            -> 200, <title>Token Packing API（微调短样本打包） - Swagger UI</title>
GET /openapi.json    -> 200, 16243 bytes；9 个路径、10 个 schema：
  GET  /healthz
  GET,POST /rounds
  GET  /rounds/{round_id}
  POST /rounds/{round_id}/finish
  POST /rounds/{round_id}/samples
  GET  /rounds/{round_id}/claim
  POST /rounds/{round_id}/packages/{package_no}/ack
  POST /rounds/{round_id}/ack
  GET  /rounds/{round_id}/packages/{package_no}
```

### 3.7 零依赖样例兼容性

用**系统 `/usr/bin/python3`（3.11.2，未安装任何第三方包）**运行
`examples/demo_client.py` 打 venv 中启动的服务：退出码 0，
日志中 63 个 `✅` 检查标记全部通过（样例仅用 urllib/json/threading 标准库）。

### 3.8 Compose 配置校验

```bash
python -c "import yaml; yaml.safe_load(open('docker-compose.yml'))"
# docker-compose.yml OK -> services: ['packing-api']
# 断言 ports == ['8000:8000'] 且含 healthcheck —— 通过
```

## 4. 未覆盖 / 未执行项（如实记录）

- 未在本沙箱执行 `docker compose up --build`：环境无 Docker daemon 且无 root
  安装能力；Dockerfile 与 compose 仅做了静态/结构校验，容器内构建与健康检查
  留待有 Docker 的环境执行（命令见 README 第 3 节）。
- 未做压测/大规模队列性能测试；DP 复杂度与优化方向见 README 第 9 节。
- 未提交 git commit（用户未要求）；所有交付物在工作区未跟踪/未提交状态。

---

# 第二阶段交付（2026-12-04）：成批更正待领样本 token ID

- 任务：分词有误时，生产端能在轮次内**成批更正待领样本的 token ID**；
  新增更正 API（每条含样本编号、旧序列、新序列，同批编号互不重复）；
  整批原子生效，失败逐条回报样本与原因、整批原状；保留排位与已占名额；
  唤醒等待中的领包按更正后队列重判封包；查包/重领仍返回原包体、训练端凭原包号确认；
  Docker Compose 启动、从 /docs 演示；实测“更正唤醒领包”与“目标先封包整批退回”。
- 工作区：`/workspace`，分支 `main`；基线 21 个用例与全部既有行为保持不变。

## 5. 实现内容（改动清单）

| 文件 | 改动 |
| --- | --- |
| `app/models.py` | 新增 `SampleCorrectionIn`（`sample_id` 必填；`old_token_ids`/`new_token_ids` 非空、非负整数校验，与 `SampleIn` 同一套规则；before 校验宽容 `id/old_tokens/new_tokens/old_seq/new_seq/old/new` 字段别名）、`CorrectionBatchIn`（`corrections` 至少 1 条；`model_validator(mode="before")` 兼容别名键 `items`）、`CorrectionItemOut`、`CorrectionBatchOut`；导入 `Any`、`model_validator` |
| `app/store.py` | 新增异常 `CorrectionBatchRejected`（HTTP 409，`code=correction_batch_rejected`）；新增原因码常量与纯函数 `check_new_correction_tokens()`（新序列业务规则，含依赖 pack_len 的超长校验）；新增 `RoundStore.correct_samples()`：轮次锁内完成批内去重 → 定位队列/已封包 → 逐条三条件校验 → 失败汇总抛出（零写入）→ 全部通过后在队列**原下标原位替换** `Sample`（保留 `sample_id/seq`）→ `cond.notify_all()` 唤醒等待 claim → 回执含每条 `queue_position/seq/old_length/new_length` 与最新计数。对既有代码零修改（纯新增 256 行） |
| `app/main.py` | 导入 4 个新模型；新增 `POST /rounds/{round_id}/samples/correct`（`response_model=CorrectionBatchOut`，tags=`samples`，含 200/409/404/422 响应示例与中文 summary/description，/docs 可直接 Try it out）；新增两个路径别名 `POST /rounds/{round_id}/corrections` 与 `POST /rounds/{round_id}/samples/corrections`（均 `include_in_schema=False`，同一处理函数）；更新 FastAPI 服务描述加入 2b 更正流程 |
| `tests/test_correction.py` | **新增 14 个专项用例**（同步 TestClient 12 个 + async httpx ASGI 2 个），覆盖成功路径排位/seq/名额、等长更正、旧序列不符原子保持、**目标先封包整批退回（任务点名②）**、编号未知、批内重复、新序列超长、轮次 404、未确认包期间更正队列其他样本且原包查/领/ack 不变、别名路径/`items` 键/短字段名与复数路径、422 结构校验、**更正唤醒等待 claim 封出新序列（任务点名①）**、更正与晚到提交共存同包 |
| `examples/demo_client.py` | 新增“步骤 6：成批更正”三组场景（唤醒、整批退回、旧序列不符），并对新包做客户端张量复核；检查数由 63 增至 **95 个 `✅`**；文档字符串与结尾摘要同步 |
| `examples/correction_walkthrough.sh` | **新增**零依赖 curl 走查脚本（18 项断言），完整演示 A 唤醒 / B 先封包退回 / C 旧序列不符，失败计数非零即 exit 1 |
| `README.md` | 需求对照表新增 8 行更正语义；目录树、/docs 操作流程（新增第 3 步）、API 参考新增 `5.3` 节（原 5.3–5.7 顺延为 5.4–5.8）、并发一致性章节、自测结果与待补事项全部更新 |
| `TEST_REPORT.md` | 本节 |

**API 契约（主路径）**

```
POST /rounds/{round_id}/samples/correct
{
  "corrections": [
    {"sample_id": "s-0001", "old_token_ids": [101,...], "new_token_ids": [102,...]}
  ]
}
```

- 成功 `200`：`{"status":"corrected","applied":true,"correction_count":N,
  "corrections":[{sample_id,seq,queue_position,old_length,new_length}],
  "queued_samples","queued_token_count","inflight_sample_count","max_unconfirmed_samples"}`。
- 整批失败 `409`：`{"error":{"code":"correction_batch_rejected","message":...,
  "details":{"round_id","correction_count","applied":false,"failure_count",
  "failures":[{"index","sample_id","reason","message", ...上下文}]}}}`。
  reason 取值：`duplicate_in_batch` / `sample_unknown` / `sample_not_queued`
  （附 `package_no/package_id/currently_outstanding`）/ `old_sequence_mismatch`
  （附 `submitted_old_token_ids/current_token_ids/current_length`）/
  `new_sequence_empty|new_sequence_not_integer|new_sequence_negative|new_sequence_too_long`。
- 结构错误（空批次、缺字段、负 token、类型错误）仍为 FastAPI 标准 `422`，与 `POST /samples` 一致。
- 兼容（均经 pytest 与真实 curl 冒烟）：别名路径 `/rounds/{id}/corrections`
  与 `/rounds/{id}/samples/corrections`；批次键 `items`；条目字段键
  `id / old_tokens / new_tokens / old_seq / new_seq / old / new`。

## 6. 测试环境（本轮实际）

| 项 | 实际情况 |
| --- | --- |
| OS / Python | Debian 12 沙箱，Linux 7.0.0-44-generic x86_64，非 root `node`(uid 1000)；系统 `/usr/bin/python3` = 3.11.2（**无 pip、无 ensurepip**，PEP 668 externally-managed） |
| 依赖准备 | 下载官方 `get-pip.py` 引导 pip 26.3 到 `~/.local`，再以 `--user --break-system-packages` 安装与 `requirements.txt` 对齐的 fastapi 0.115.6、uvicorn 0.34.0、pydantic 2.14.4，以及 pytest 8.3.4、httpx 0.28.1、PyYAML（仅配置校验用） |
| Docker | **仍不可用**：`which docker/docker-compose/podman` 无结果；无 `/var/run/docker.sock`、无 `DOCKER_HOST`；无 sudo；`CapEff=0`；`unshare -Urn` → Operation not permitted（非特权 userns 被禁）；全盘无 dockerd 二进制。PyPI 与 `registry-1.docker.io/v2/` 网络可达（后者 401 为未带 token 的正常响应） |
| 服务实测方式 | 以 Dockerfile CMD 的等价命令 `python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000` 后台启动（最终代码日志 `/tmp/pack-uvicorn-final.log`，PID 706，全程无 traceback）；一键脚本另在 8014/8015 端口自启自停 |

## 7. 自动化测试结果

命令：`python3 -m pytest tests/ -q`（在 `/workspace`，`pytest.ini` 配置 `pythonpath=.`）

结果（最终代码）：**35 passed, 1 warning in ~4.2s**（warning 仍为 Starlette TestClient 的 anyio 别名 DeprecationWarning，与本项目代码无关）。

```
tests/test_packing.py ........                                                   7 passed
tests/test_api.py ..............                                                 14 passed（基线，无修改）
tests/test_correction.py ..............                                         14 passed（本轮新增）
======================== 35 passed, 1 warning in 4.21s ========================
```

新增 14 用例全部 PASSED（名称见 `tests/test_correction.py`），其中两条任务点名主线的自动化版本：

- `test_correction_wakes_waiting_claim_and_seals_corrected_sequence` PASSED
- `test_target_sealed_first_causes_whole_batch_rollback` PASSED

最终交付前又完整复跑一次 `python3 -m pytest tests/ -q` → 35 passed；
一键脚本 `PORT=8015 ... run_selftest.sh` 内的 pytest 同样为 35 passed。

静态核对：`python3 -m compileall app examples tests scripts` 退出码 0；
对三个改动的 app 文件与 HEAD 基线 blob 做 `diff -u` 复核：`store.py` 纯新增、
`main.py`/`models.py` 仅新增导入、描述文本与新路由/模型/别名归一，未改动既有封包、
领包、ack、配额逻辑。

## 8. 真实 HTTP 实测（对运行中的 uvicorn，非 TestClient）

### 8.1 任务点名①：更正唤醒领包（`examples/correction_walkthrough.sh` A 段）

最终代码复跑轮次 `corr-wake-1796349139`（首次实测轮次 `corr-wake-1796348478`，
两次结果一致）：`pack_len=32, min_tokens=30, claim_wait_seconds=5`。
先提交 `corr-wake` 旧序列 `[101]*6`（长度 6，远低于 30）；后台发起
`GET /claim`，sleep 1.2s 待其进入 Condition 等待；随后 POST 更正
`old=[101]*6 → new=[201]*30`。真实响应与被唤醒包摘要（最终日志 `/tmp/correction-walk-final.log`）：

```
POST /rounds/corr-wake-1796349139/samples/correct -> HTTP 200
{"status":"corrected","applied":true,"correction_count":1,
 "corrections":[{"sample_id":"corr-wake","seq":1,"queue_position":0,
                 "old_length":6,"new_length":30}],
 "queued_samples":1,"queued_token_count":30,"inflight_sample_count":1,
 "max_unconfirmed_samples":10}

被唤醒的领包：
status=package package_no=1 samples=['corr-wake'] wait_ms=1202.0 real=30 padding=2
token_ids = [201 x30, 0, 0]
```

断言（脚本内 json 断言 + `✅` 计数）全部通过：更正 200、回执排位/序号/长度正确、
claim 确实经历等待（最终 `wait_ms=1202.0 ≥ 700`；首次为 1212.0）并按**更正后队列**
重新选组合封包、新序列逐 token 正确、凭原包号 1 ack `advanced=true`、
finish 后 claim → 410 ended。

扩展样例 `examples/demo_client.py` 步骤 6a 在最终代码的一键脚本中复测，实测
`wait_ms=1002.0`（其线程 sleep 1.0s；早先独立运行为 1001.0），并通过
`verify_package` 对 32×32 掩码/位置/标签/损失位做了客户端复核。

### 8.2 任务点名②：目标先封包导致整批退回（walkthrough B 段）

最终复跑轮次 `corr-rollback-1796349139`（首次 `corr-rollback-1796348478`，
响应结构完全一致）：`pack_len=8, min_tokens=1`。先提交
`corr-sealed=[1..8]`（恰好满长）与 `corr-queued=[9,9]`；首次 claim 立即以
零填充封出**包 1**（仅含 `corr-sealed`，`token_ids=[1,2,3,4,5,6,7,8]`，
`corr-queued` 留队）。随后提交两条例子的整批更正：

```json
{"corrections":[
  {"sample_id":"corr-sealed","old_token_ids":[1,2,3,4,5,6,7,8],
   "new_token_ids":[8,7,6,5,4,3,2,1]},
  {"sample_id":"corr-queued","old_token_ids":[9,9],"new_token_ids":[99,99,99]}]}
```

真实响应（HTTP 409，最终日志原文）：

```json
{"error":{"code":"correction_batch_rejected",
 "message":"整批更正未生效：1 条校验未通过（共 2 条），整批保持原状",
 "details":{"round_id":"corr-rollback-1796349139","correction_count":2,
   "applied":false,"failure_count":1,"failures":[
     {"index":0,"sample_id":"corr-sealed","reason":"sample_not_queued",
      "message":"样本 'corr-sealed' 已封入包 1（package_id=corr-rollback-1796349139-p0001），不在待领队列中，不能更正；已封包体保持原样，训练端仍凭原包号确认",
      "package_no":1,"package_id":"corr-rollback-1796349139-p0001",
      "currently_outstanding":true}]}}}
```

随后逐项实测（全部 ✅）：

- `GET /rounds/.../packages/1` → 200，`token_ids` 仍为 `[1..8]`（原包体未改写）；
- `GET /rounds/.../claim` → 200，`package_no=1, replayed=true`，内容与原包完全一致；
- `POST .../packages/1/ack` → 200 `advanced=true`（训练端仍凭原包号确认）；
- 再 `GET claim` → **包 2**：`samples=['corr-queued']`、
  `token_ids=[9,9,0,0,0,0,0,0]`——同批中合法的 `corr-queued` 因整批原子性
  同样未被写入，新序列 `[99,99,99]` 没有生效；
- ack 包 2 → finish → claim `HTTP 410 status=ended`。

### 8.3 旧序列不符与并发压测

- walkthrough C 段：批次中 `m1` 旧序列故意给 `[9,9,9]`（当前 `[1,2,3]`）、
  `m2` 给合法更正 → HTTP 409，`failures[0].reason=old_sequence_mismatch`
  且回传 `current_token_ids=[1,2,3]`；随后封包 `token_ids[:5]=[1,2,3,4,5]`
  证明无部分写入。
- 并发压测脚本 `/tmp/work/stress_correct.py`（stdlib + threading，打真实 8000 服务）：
  - 20 个线程用 Barrier 同时对 20 个互不相交样本发单条更正（旧 `[i+1]` → 新长度 2）：
    **20/20 HTTP 200**；`GET /rounds` 终态 `queued_samples=20,
    queued_token_count=40, inflight_sample_count=20`（无丢失更新、名额不变）。
  - 10 个并发混合批次（每条都含一个陈旧旧序列的公共 `anchor` + 一个合法
    独立条目 `v_i`）：**10/10 HTTP 409** 且均含 `old_sequence_mismatch`；
    终态 `queued_token_count=11`（10 个长度 1 + anchor 长度 1），无部分写入。

### 8.4 端到端样例与一键脚本

- `python3 -I examples/demo_client.py http://127.0.0.1:8000`（最终代码前的独立运行为同一主契约）→ **exit 0**，日志 `/tmp/demo-corr.log` 中 `grep -c "  ✅"` = **95**、`  ❌` = **0**；新增步骤 6 的检查（含两次 `verify_package` 张量复核）全部通过。
- 最终代码一键复跑：`PORT=8015 PYTHON=python3 bash scripts/run_selftest.sh` → **exit 0**：
  先 **`35 passed`**，再自启 uvicorn、跑完整 demo_client（含更正步骤，95 个 ✅），
  结束自动关停服务（日志 `/tmp/selftest-final.log`；首轮 8014 的日志 `/tmp/selftest-corr.log` 为 34 passed 版本）。
- `BASE=http://127.0.0.1:8000 bash examples/correction_walkthrough.sh`
  最终代码复跑 → **18 项通过 / 0 失败 / exit 0**（日志 `/tmp/correction-walk-final.log`；
  首次运行日志 `/tmp/correction-walk.log` 同样 18/18）。
- 别名兼容真实冒烟：对最终 8000 服务用 `/rounds/{id}/samples/corrections` +
  `{"corrections":[{"id":"a","old":[1,2],"new":[3,4]}]}` 与
  `/rounds/{id}/corrections` + `{"items":[{"sample_id":"a","old_tokens":[3,4],
  "new_tokens":[5,6,7]}]}` 均返回 200，随后 claim 封出 `[5,6,7,0,0,0,0,0]`。
- 第一轮的 `examples/curl_walkthrough.sh` 与 21 个基线用例本轮未改逻辑、
  全部仍通过（README 第 8 节保留其历史实测证据；最终 selftest 中基线晚到场景
  实测 `wait_ms=802.0`）。
- **交付前最终复跑（对应当前工作区最终字节）**：`python3 -m pytest tests/ -q`
  → 35 passed；`python3 -m compileall app examples tests scripts` 与
  `bash -n` 两个 shell 脚本均通过；用最终代码重启 uvicorn（PID 918，
  日志 `/tmp/pack-uvicorn-delivered.log` 全程无 traceback/500），
  `GET /docs` → 200；再跑 `examples/correction_walkthrough.sh` →
  **18/18 ✅、exit 0**（日志 `/tmp/correction-walk-delivered.log`）；
  最后扩展的批次键别名 `{"updates":[...]}` 真实 POST → 200 且正确写入
  `old_length=1/new_length=2`。

### 8.5 /docs 与 OpenAPI

后台 uvicorn（8000）实测：

```
GET /docs        -> 200，<title>Token Packing API（微调短样本打包） - Swagger UI</title>
GET /openapi.json-> 200，22291 bytes；paths=10（新增 POST /rounds/{id}/samples/correct）
schemas=14：新增 CorrectionBatchIn / SampleCorrectionIn / CorrectionBatchOut / CorrectionItemOut
```

在 `/docs` 的 **samples** 分组可见新接口，请求体示例与 200/409 响应示例已内置，
可直接 Try it out（即题目要求的“从 /docs 演示”）。两个别名路径
`POST /rounds/{id}/corrections` 与 `POST /rounds/{id}/samples/corrections`
按设计 `include_in_schema=False`（不重复展示），但路由均已注册，
经 `test_alias_path_and_items_body_key`、`test_alternative_field_keys_and_plural_path_alias`
与真实 curl 冒烟验证。

### 8.6 Docker Compose 核对

```bash
python3 -c "import yaml; c=yaml.safe_load(open('docker-compose.yml')); ..."
# compose OK; services: ['packing-api']
# build: . | image: token-packing-api:1.0.0
# ports: ['8000:8000']
# healthcheck: CMD python -c "import urllib.request; ... /healthz ..."
```

`Dockerfile`（`python:3.11-slim`、先装 `requirements.txt` 再拷 `app/`、
非 root uid 10001、`CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]`）
无需修改即会包含新代码；`.dockerignore` 不影响运行镜像。本沙箱无 Docker 守护进程
（见第 6 节），未执行 `docker compose up --build`；已用与 CMD 相同的启动命令
完成全部真实 HTTP 实测。在有 Docker 的环境执行 README 第 3 节的
`docker compose up --build -d` 后访问 `http://localhost:8000/docs` 即可复现。

## 9. 本轮待补事项（如实记录）

1. **未实际运行 Docker Compose**：沙箱无 docker 二进制/daemon、无 root、
   userns 被禁；仅完成 YAML 结构校验与同命令本地实测。需在带 Docker 的
   机器上执行一次 `docker compose up --build` 验证镜像构建与健康检查
   （构建需访问 PyPI/Docker Hub，本轮已验证网络可达）。
2. **更正仅覆盖待领队列**：已封包样本（含未确认包与历史包）按设计不可更正，
   这是“原包体/原包号确认”语义的基础；若未来需要更正已封包内容，应另设计
   “封包修订/重发新包号”流程，不能改写既有 Package。
3. **无更正审计/历史版本**：旧序列仅在 `old_sequence_mismatch` 响应中回显；
   生产审计需要时可加更正事件日志或持久化（与整体内存存储限制一起迁移）。
4. **批次规模与请求体**：未设条目上限，超大批次建议分批（每批数百条）；
   若接入网关应加请求体大小与速率限制。
5. **版本号未 bump**：`app/__init__.py` 与 FastAPI `version`、compose image
   tag 仍为 `1.0.0`（本轮聚焦功能，避免无关版本漂移）；发布时可统一升到 1.1.0。
6. 未提交 git commit（用户未要求）；注意当前 git 索引呈现基线文件“已暂存删除”、
   工作区为同名新文件的状态（环境归档方式所致），所有本轮改动都在 `/workspace`
   工作区文件中，测试与脚本可直接运行。
