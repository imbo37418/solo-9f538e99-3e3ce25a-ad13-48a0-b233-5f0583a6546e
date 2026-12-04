#!/usr/bin/env python3
"""Token Packing API 端到端样例客户端（仅使用 Python 标准库）。

演示完整业务闭环：
  1. 健康检查；
  2. 独立小轮次区分“暂空”(200 status=empty) 与“已结束”(410 status=ended)；
  3. 主轮次：先交两条样本 -> 发起领包（服务端未达期望量开始等）->
     0.8s 后生产端线程提交“晚到样本” -> 同一包封包（零填充、达到期望量）；
  4. 未确认期间再次领包 -> 重领原包；凭包号 ack -> 名额释放；重复 ack -> 幂等不推进；
  5. 提交一批样本，演示 DP 选填充位最少组合（一条较短候选落选留队）；
  6. finish 报送完成，剩余样本“送完即发”；
  7. 配额拒收演示（409 unconfirmed_quota_exceeded）；
  8. 成批 token 更正：更正唤醒等待中的领包按新序列封包、
     目标已先封包时整批退回且同批其他条目不变、旧序列不符逐条回报。

用法：
    python examples/demo_client.py [BASE_URL]
    # 或 PACK_API_BASE=http://127.0.0.1:8000 python examples/demo_client.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "PACK_API_BASE", "http://127.0.0.1:8000"
)
TIMEOUT = 15
FAILURES: list[str] = []


def call(method: str, path: str, payload: dict | None = None):
    url = BASE.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return exc.code, body


def check(condition: bool, message: str) -> None:
    mark = "✅" if condition else "❌"
    print(f"  {mark} {message}")
    if not condition:
        FAILURES.append(message)


def title(text: str) -> None:
    print("\n" + "=" * 76)
    print(text)
    print("=" * 76)


def render_mask(mask: list[list[int]]) -> list[str]:
    return ["".join("#" if v else "." for v in row) for row in mask]


def verify_package(pkg: dict) -> None:
    """客户端侧复核返回张量的形状、块内因果掩码与标签约定。"""
    length = pkg["pack_len"]
    check(len(pkg["token_ids"]) == length, f"token_ids 长度={length}")
    check(len(pkg["position_ids"]) == length, f"position_ids 长度={length}")
    mask = pkg["causal_mask"]
    check(len(mask) == length and all(len(row) == length for row in mask),
          f"causal_mask 形状=[{length}][{length}]")
    check(pkg["padding_count"] == length - pkg["real_token_count"], "padding_count 与真实长度一致")

    for span in pkg["samples"]:
        start, size = span["start"], span["length"]
        for p in range(size):
            i = start + p
            check(mask[i][i] == 1, f"样本 {span['sample_id']} 位置 {p} 对角可见") if p == 0 else None
            for j in range(start, start + p + 1):
                assert mask[i][j] == 1, "当前位置及前文必须可见"
            for j in range(start + p + 1, length):
                assert mask[i][j] == 0, "不得看同一样本未来位置或其他样本/填充"
    for i in range(pkg["real_token_count"], length):
        assert sum(mask[i]) == 0, "填充查询行必须全屏蔽"

    for i in range(length):
        if pkg["loss_mask"][i] == 1:
            assert pkg["labels"][i] == pkg["token_ids"][i + 1], "损失位标签=同样本下一 token"
        else:
            assert pkg["labels"][i] == -100, "末 token/填充标签必须为 -100"


def main() -> int:
    print(f"目标服务：{BASE}")

    status, health = call("GET", "/healthz")
    check(status == 200 and health.get("status") == "ok", f"健康检查 {status} {health}")

    # ------------------------------------------------------------------
    # 1) 暂空 vs 已结束
    # ------------------------------------------------------------------
    title("步骤 1：无样本时区分「暂空」与「已结束」")
    empty_rid = f"demo-empty-{int(time.time())}"
    status, body = call("POST", "/rounds", {
        "round_id": empty_rid,
        "pack_len": 8,
        "min_tokens": 4,
        "claim_wait_seconds": 0.6,
        "max_unconfirmed_samples": 4,
    })
    check(status == 200, f"开轮 {empty_rid}: {status}")

    t0 = time.time()
    status, empty = call("GET", f"/rounds/{empty_rid}/claim")
    elapsed = time.time() - t0
    print(f"  空轮领包响应：HTTP {status} {json.dumps(empty, ensure_ascii=False)}")
    check(status == 200 and empty.get("status") == "empty", "进行中且无样本 -> 200 status=empty（暂空）")
    check(elapsed >= 0.5, f"确实等待了窗口时间（实测 {elapsed:.2f}s）")

    status, _ = call("POST", f"/rounds/{empty_rid}/finish")
    check(status == 200, "报送完成 finish")
    status, ended = call("GET", f"/rounds/{empty_rid}/claim")
    print(f"  结束后领包响应：HTTP {status} {json.dumps(ended, ensure_ascii=False)}")
    check(status == 410 and ended.get("status") == "ended", "送完且排空 -> 410 status=ended（已结束）")

    # ------------------------------------------------------------------
    # 2) 晚到样本 + 重领 + 确认
    # ------------------------------------------------------------------
    title("步骤 2：晚到样本进入等待中的包；重领原包；ack 释放名额")
    rid = f"demo-main-{int(time.time())}"
    status, _ = call("POST", "/rounds", {
        "round_id": rid,
        "pack_len": 24,
        "min_tokens": 18,
        "claim_wait_seconds": 3.0,
        "max_unconfirmed_samples": 12,
        "pad_token_id": 0,
    })
    check(status == 200, f"开轮 {rid}（pack_len=24, min_tokens=18, wait=3s）")

    status, acc1 = call("POST", f"/rounds/{rid}/samples",
                        {"sample_id": "demo-001", "token_ids": list(range(101, 107))})
    check(status == 200 and acc1["length"] == 6, "提交 demo-001（长度 6）")
    status, acc2 = call("POST", f"/rounds/{rid}/samples",
                        {"sample_id": "demo-002", "token_ids": list(range(201, 209))})
    check(status == 200 and acc2["length"] == 8, "提交 demo-002（长度 8）；当前最优合计 14 < 18，领包将等待")

    late_payload = {"sample_id": "demo-late", "token_ids": list(range(301, 311))}
    late_result: dict = {}

    def submit_late() -> None:
        time.sleep(0.8)
        st, bd = call("POST", f"/rounds/{rid}/samples", late_payload)
        late_result["status"] = st
        late_result["body"] = bd
        print(f"  [生产端线程] 晚到样本 demo-late（长度 10）提交结果 HTTP {st}")

    timer = threading.Thread(target=submit_late, daemon=True)
    timer.start()

    status, pkg = call("GET", f"/rounds/{rid}/claim")
    timer.join(timeout=5)
    check(status == 200, f"领包成功 HTTP {status}")
    if status != 200:
        print(json.dumps(pkg, ensure_ascii=False, indent=2))
        return _finish(FAILURES)

    ids = [sp["sample_id"] for sp in pkg["samples"]]
    print(f"  包号={pkg['package_no']} package_id={pkg['package_id']}")
    print(f"  入选样本顺序={ids}")
    print(f"  token_ids={pkg['token_ids']}")
    print(f"  position_ids={pkg['position_ids']}")
    print(f"  labels={pkg['labels']}")
    print(f"  loss_mask={pkg['loss_mask']}")
    print(f"  填充位数 padding_count={pkg['padding_count']}，等包耗时 wait_ms={pkg['wait_ms']}")
    print("  因果掩码（#=可见，.=屏蔽；每行对应一个位置）：")
    for idx, row in enumerate(render_mask(pkg["causal_mask"])):
        print(f"    {idx:02d} {row}")

    check(ids == ["demo-001", "demo-002", "demo-late"], "晚到样本被纳入同一个包且顺序为 FIFO")
    check(pkg["padding_count"] == 0, "6+8+10=24 恰好满包，填充位为 0")
    check(pkg["real_token_count"] == 24, "真实 token 数=24")
    check(pkg["wait_ms"] >= 500, f"等包耗时反映晚到等待（{pkg['wait_ms']}ms）")
    verify_package(pkg)

    # 重领
    status, replay = call("GET", f"/rounds/{rid}/claim")
    check(status == 200 and replay["replayed"] is True, "未确认期间再次 claim -> replayed=True")
    check(replay["package_no"] == pkg["package_no"], "重领返回同一包号")
    check(replay["token_ids"] == pkg["token_ids"], "重领内容与原包完全一致")

    # 首次确认
    status, ack = call("POST", f"/rounds/{rid}/packages/{pkg['package_no']}/ack")
    check(status == 200 and ack["advanced"] is True and ack["duplicate"] is False,
          f"凭包号 {pkg['package_no']} 首次确认推进，释放 {ack.get('released_sample_count')} 个样本名额")
    check(ack["inflight_sample_count"] == 0, "确认后未确认样本计数归零")

    # 重复确认
    status, dup = call("POST", f"/rounds/{rid}/packages/{pkg['package_no']}/ack")
    check(status == 200 and dup["duplicate"] is True and dup["advanced"] is False,
          "重复确认返回 duplicate=True 且不推进、不重复释放")

    # ------------------------------------------------------------------
    # 3) 最小填充组合选择
    # ------------------------------------------------------------------
    title("步骤 3：封包时从待领样本选填充位最少的组合（DP）")
    batch = [
        ("demo-010", 5, 401),
        ("demo-011", 9, 501),
        ("demo-012", 7, 601),
        ("demo-013", 4, 701),
    ]
    for sid, size, start in batch:
        st, bd = call("POST", f"/rounds/{rid}/samples",
                      {"sample_id": sid, "token_ids": list(range(start, start + size))})
        check(st == 200, f"提交 {sid}（长度 {size}）")

    status, pkg2 = call("GET", f"/rounds/{rid}/claim")
    ids2 = [sp["sample_id"] for sp in pkg2["samples"]]
    print(f"  包 {pkg2['package_no']} 入选={ids2}，padding_count={pkg2['padding_count']}")
    print(f"  各段={pkg2['samples']}")
    check(ids2 == ["demo-010", "demo-011", "demo-012"],
          "强制队首 demo-010(5)；剩余容量 19 下选 9+7=16（合计21，填充3）优于其他组合")
    check(pkg2["padding_count"] == 3, "填充位=24-21=3")
    verify_package(pkg2)

    status, info = call("GET", f"/rounds/{rid}")
    check(info["queued_samples"] == 1 and info["queued_token_count"] == 4,
          "未入选的 demo-013（长度4）留在待领队列")

    status, ack2 = call("POST", f"/rounds/{rid}/packages/{pkg2['package_no']}/ack")
    check(ack2["advanced"] is True and ack2["inflight_sample_count"] == 1,
          "确认包2后，队列中仅剩 demo-013 计入未确认")

    # ------------------------------------------------------------------
    # 4) 送完即发
    # ------------------------------------------------------------------
    title("步骤 4：最后样本 + finish 报送完成，剩余样本送完即发")
    status, _ = call("POST", f"/rounds/{rid}/samples",
                    {"sample_id": "demo-020", "token_ids": list(range(801, 804))})
    check(status == 200, "提交最后一条样本 demo-020（长度 3）")
    status, fin = call("POST", f"/rounds/{rid}/finish")
    check(status == 200 and fin["finished"] is True, "生产端报送完成 finish")

    status, pkg3 = call("GET", f"/rounds/{rid}/claim")
    check(status == 200, f"结束前最后一包封包 HTTP {status}")
    ids3 = [sp["sample_id"] for sp in pkg3.get("samples", [])]
    print(f"  包 {pkg3.get('package_no')} 入选={ids3}，padding_count={pkg3.get('padding_count')}")
    check(ids3 == ["demo-013", "demo-020"], "finish 后不再等待，队列剩余样本整条入包")
    check(pkg3.get("padding_count") == 17, "7 个真实 token + 17 填充")
    verify_package(pkg3)

    status, ack3 = call("POST", f"/rounds/{rid}/packages/{pkg3['package_no']}/ack")
    check(ack3["advanced"] is True, "确认最后一包")

    status, ended = call("GET", f"/rounds/{rid}/claim")
    print(f"  最终领包：HTTP {status} {json.dumps(ended, ensure_ascii=False)}")
    check(status == 410 and ended.get("status") == "ended", "全部排空后 claim -> 410 ended")
    check(ended.get("package_count") == 3 and ended.get("acked_count") == 3, "3 个包全部确认")

    # ------------------------------------------------------------------
    # 5) 配额拒收
    # ------------------------------------------------------------------
    title("步骤 5：未确认样本数上限触发拒收")
    qid = f"demo-quota-{int(time.time())}"
    status, _ = call("POST", "/rounds", {
        "round_id": qid, "pack_len": 8, "min_tokens": 1,
        "claim_wait_seconds": 0.2, "max_unconfirmed_samples": 1,
    })
    check(status == 200, f"开配额轮次 {qid}（上限 1）")
    status, _ = call("POST", f"/rounds/{qid}/samples",
                     {"sample_id": "q1", "token_ids": [1, 2]})
    check(status == 200, "第 1 条样本被接受（占用唯一名额）")
    status, rejected = call("POST", f"/rounds/{qid}/samples",
                            {"sample_id": "q2", "token_ids": [3]})
    print(f"  超限提交响应：HTTP {status} {json.dumps(rejected, ensure_ascii=False)}")
    check(status == 409 and rejected["error"]["code"] == "unconfirmed_quota_exceeded",
          "第 2 条样本被 409 拒收")
    status, qpkg = call("GET", f"/rounds/{qid}/claim")
    check(status == 200 and qpkg["samples"][0]["sample_id"] == "q1", "领出 q1 所在包")
    status, qack = call("POST", f"/rounds/{qid}/packages/1/ack")
    check(qack["advanced"] is True and qack["inflight_sample_count"] == 0, "ack 后名额释放")
    status, q2 = call("POST", f"/rounds/{qid}/samples",
                      {"sample_id": "q2", "token_ids": [3]})
    check(status == 200, "名额释放后 q2 可以提交")
    call("POST", f"/rounds/{qid}/finish")
    qlast = call("GET", f"/rounds/{qid}/claim")[1]
    call("POST", f"/rounds/{qid}/packages/{qlast['package_no']}/ack")

    # ------------------------------------------------------------------
    # 6) 成批 token 更正（本轮新增能力）
    #    6a 更正唤醒等待中的 claim：错误短序列 -> 达到 min_tokens 的新序列
    #    6b 目标先封包 -> 整批退回，同批合法条目也保持原状
    #    6c 旧序列不符 -> 逐条回报原因，整批不写入
    # ------------------------------------------------------------------
    title("步骤 6：成批更正待领样本 token（原子生效 / 唤醒领包 / 整批退回）")

    # 6a) 更正唤醒领包
    crid = f"demo-correct-wake-{int(time.time())}"
    status, _ = call("POST", "/rounds", {
        "round_id": crid,
        "pack_len": 32,
        "min_tokens": 30,
        "claim_wait_seconds": 4.0,
        "max_unconfirmed_samples": 10,
    })
    check(status == 200, f"开更正唤醒轮次 {crid}（pack_len=32, min_tokens=30）")
    status, _ = call("POST", f"/rounds/{crid}/samples",
                     {"sample_id": "corr-wake", "token_ids": [101] * 6})
    check(status == 200, "提交分词有误的 corr-wake（旧序列长度 6 < min_tokens=30）")

    wake_claim: dict = {}

    def claim_corr_wake() -> None:
        st, bd = call("GET", f"/rounds/{crid}/claim")
        wake_claim["status"] = st
        wake_claim["body"] = bd

    claim_thread = threading.Thread(target=claim_corr_wake, daemon=True)
    claim_thread.start()
    time.sleep(1.0)  # 确保 claim 已进入“未达期望量，等待”状态

    status, corr = call("POST", f"/rounds/{crid}/samples/correct", {
        "corrections": [{
            "sample_id": "corr-wake",
            "old_token_ids": [101] * 6,
            "new_token_ids": [201] * 30,
        }],
    })
    print(f"  [更正-唤醒] 响应 HTTP {status}: {json.dumps(corr, ensure_ascii=False)}")
    check(status == 200 and corr.get("applied") is True
          and corr.get("correction_count") == 1,
          "更正批次整批生效（200 applied=true）")
    crow = corr.get("corrections", [{}])[0]
    check(crow.get("queue_position") == 0 and crow.get("seq") == 1
          and crow.get("old_length") == 6 and crow.get("new_length") == 30,
          "更正保留 seq=1 与队列排位 0，长度回执 6 -> 30")

    claim_thread.join(timeout=8)
    cw_status = wake_claim.get("status")
    cw_pkg = wake_claim.get("body", {})
    check(cw_status == 200 and cw_pkg.get("status") == "package",
          f"更正唤醒的领包成功 HTTP {cw_status}")
    if cw_status == 200:
        print(f"  [更正-唤醒] 被唤醒封包 package_no={cw_pkg.get('package_no')} "
              f"wait_ms={cw_pkg.get('wait_ms')} padding={cw_pkg.get('padding_count')}")
        check([s["sample_id"] for s in cw_pkg.get("samples", [])] == ["corr-wake"],
              "被唤醒的领包只含 corr-wake")
        check(cw_pkg.get("token_ids") == [201] * 30 + [0, 0],
              "封包使用更正后的新序列（30 个 201 + 2 个补齐 0）")
        check(cw_pkg.get("real_token_count") == 30 and cw_pkg.get("padding_count") == 2,
              "更正后真实 token=30 达到 min_tokens，立即按原规则封包")
        check(cw_pkg.get("wait_ms", 0) >= 700,
              f"claim 确实等待并被更正唤醒（wait_ms={cw_pkg.get('wait_ms')}）")
        verify_package(cw_pkg)
        status, ack = call("POST", f"/rounds/{crid}/packages/1/ack")
        check(status == 200 and ack.get("advanced") is True, "唤醒包仍凭原包号 1 确认")
    call("POST", f"/rounds/{crid}/finish")
    status, ended = call("GET", f"/rounds/{crid}/claim")
    check(status == 410 and ended.get("status") == "ended", "唤醒轮次收尾 410 ended")

    # 6b) 目标先封包 -> 整批退回
    rrid = f"demo-correct-rollback-{int(time.time())}"
    status, _ = call("POST", "/rounds", {
        "round_id": rrid,
        "pack_len": 8,
        "min_tokens": 1,
        "claim_wait_seconds": 0.2,
        "max_unconfirmed_samples": 10,
    })
    check(status == 200, f"开整批退回轮次 {rrid}（pack_len=8）")
    call("POST", f"/rounds/{rrid}/samples",
         {"sample_id": "corr-sealed", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8]})
    call("POST", f"/rounds/{rrid}/samples",
         {"sample_id": "corr-queued", "token_ids": [9, 9]})
    status, spkg = call("GET", f"/rounds/{rrid}/claim")
    check(status == 200 and spkg.get("package_no") == 1
          and [s["sample_id"] for s in spkg.get("samples", [])] == ["corr-sealed"],
          "corr-sealed 满长先被封入包 1（corr-queued 仍在队列）")

    status, rejected = call("POST", f"/rounds/{rrid}/samples/correct", {
        "corrections": [
            {"sample_id": "corr-sealed",
             "old_token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
             "new_token_ids": [8, 7, 6, 5, 4, 3, 2, 1]},
            {"sample_id": "corr-queued",
             "old_token_ids": [9, 9],
             "new_token_ids": [99, 99, 99]},
        ]
    })
    print(f"  [更正-退回] 响应 HTTP {status}: "
          f"{json.dumps(rejected, ensure_ascii=False)[:700]}")
    check(status == 409
          and rejected.get("error", {}).get("code") == "correction_batch_rejected",
          "含已封包目标的批次返回 409 correction_batch_rejected")
    details = rejected.get("error", {}).get("details", {})
    failures = details.get("failures", [])
    check(details.get("applied") is False and len(failures) == 1
          and failures[0].get("sample_id") == "corr-sealed"
          and failures[0].get("reason") == "sample_not_queued"
          and failures[0].get("package_no") == 1,
          "失败明细精确回报 corr-sealed / sample_not_queued / package_no=1")

    status, orig = call("GET", f"/rounds/{rrid}/packages/1")
    check(status == 200 and orig.get("token_ids") == [1, 2, 3, 4, 5, 6, 7, 8],
          "查包 1 仍返回原包体（更正未触及已封包）")
    status, replay = call("GET", f"/rounds/{rrid}/claim")
    check(status == 200 and replay.get("package_no") == 1
          and replay.get("replayed") is True
          and replay.get("token_ids") == [1, 2, 3, 4, 5, 6, 7, 8],
          "重领照常返回原包 1（replayed=true，包体不变）")
    status, ack = call("POST", f"/rounds/{rrid}/packages/1/ack")
    check(status == 200 and ack.get("advanced") is True, "训练端仍凭原包号 1 确认")

    status, qpkg = call("GET", f"/rounds/{rrid}/claim")
    check(status == 200 and qpkg.get("package_no") == 2
          and [s["sample_id"] for s in qpkg.get("samples", [])] == ["corr-queued"],
          "确认包 1 后 corr-queued 封入包 2")
    check(qpkg.get("token_ids") == [9, 9, 0, 0, 0, 0, 0, 0],
          "被退回批次中 corr-queued 的新序列 [99,99,99] 未生效，仍是旧序列 [9,9]")
    verify_package(qpkg)
    call("POST", f"/rounds/{rrid}/packages/2/ack")
    call("POST", f"/rounds/{rrid}/finish")
    status, ended = call("GET", f"/rounds/{rrid}/claim")
    check(status == 410 and ended.get("status") == "ended", "整批退回轮次收尾 410 ended")

    # 6c) 旧序列不符 -> 整批保留原状
    mrid = f"demo-correct-mismatch-{int(time.time())}"
    call("POST", "/rounds", {"round_id": mrid, "pack_len": 16, "min_tokens": 1,
                             "claim_wait_seconds": 0.2, "max_unconfirmed_samples": 8})
    call("POST", f"/rounds/{mrid}/samples", {"sample_id": "m1", "token_ids": [1, 2, 3]})
    call("POST", f"/rounds/{mrid}/samples", {"sample_id": "m2", "token_ids": [4, 5]})
    status, mism = call("POST", f"/rounds/{mrid}/samples/correct", {
        "corrections": [
            {"sample_id": "m1", "old_token_ids": [9, 9, 9], "new_token_ids": [7, 7]},
            {"sample_id": "m2", "old_token_ids": [4, 5], "new_token_ids": [40, 50, 51]},
        ]
    })
    check(status == 409
          and mism.get("error", {}).get("details", {}).get("failures", [{}])[0]
          .get("reason") == "old_sequence_mismatch"
          and mism["error"]["details"]["failures"][0]["sample_id"] == "m1",
          "旧序列不符回报 old_sequence_mismatch 并携带当前序列")
    status, mpkg = call("GET", f"/rounds/{mrid}/claim")
    check(mpkg.get("token_ids", [])[:5] == [1, 2, 3, 4, 5],
          "旧序列不符整批退回：m1/m2 均保持原始序列封包")
    call("POST", f"/rounds/{mrid}/packages/1/ack")
    call("POST", f"/rounds/{mrid}/finish")
    call("GET", f"/rounds/{mrid}/claim")

    return _finish(FAILURES)


def _finish(failures: list[str]) -> int:
    title("样例运行结果")
    if failures:
        print(f"❌ {len(failures)} 项检查未通过：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("✅ 全部检查通过：晚到并入包、重领原包、幂等确认、配额拒收、")
    print("   最小填充组合、finish 即发、暂空/结束区分，")
    print("   以及成批更正唤醒领包、目标先封包整批退回、旧序列不符原子保持均符合预期。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
