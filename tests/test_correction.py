"""成批 token 更正 API（POST /rounds/{id}/samples/correct）测试。

覆盖任务要求的每一条语义：

* 整批原子生效：全部条目通过校验才写入；成功后保留样本队列排位、
  提交序号 seq 与已占名额（inflight 计数不变）；
* 失败逐条回报样本与原因、整批保留原状：
  - 目标已先被封包（含任务点名的“目标先封包导致整批退回”）；
  - 样本编号在轮次中不存在；
  - 同批编号互不重复；
  - 旧序列与当前序列不符；
  - 新序列违反交样规则（超长等）；
* 更正 ``notify_all`` 唤醒正在等待的 claim，按更正后的队列重新选组合、
  重新判定封包条件（任务点名的“更正唤醒领包”）；
* 更正与生产端继续交样、训练端按原规则封包共存；
* 已封包的原包体不受更正影响：查包、重领仍返回原包，训练端仍凭原包号 ack；
* 路径别名 /rounds/{id}/corrections 与请求体别名键 items 可用；
* 请求结构级校验（空批次、缺字段、负 token）返回 422。
"""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def new_round_id(prefix: str = "corr") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def create_round(client: TestClient, **overrides) -> str:
    body = {
        "pack_len": 16,
        "min_tokens": 8,
        "claim_wait_seconds": 0.3,
        "max_unconfirmed_samples": 10,
    }
    body.update(overrides)
    resp = client.post("/rounds", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["round_id"]


def submit(client: TestClient, rid: str, sample_id: str, tokens: list[int]):
    return client.post(
        f"/rounds/{rid}/samples",
        json={"sample_id": sample_id, "token_ids": tokens},
    )


def correct(client: TestClient, rid: str, corrections: list[dict], path: str | None = None):
    url = f"/rounds/{rid}{path or '/samples/correct'}"
    return client.post(url, json={"corrections": corrections})


def correction_item(sid: str, old: list[int], new: list[int]) -> dict:
    return {"sample_id": sid, "old_token_ids": old, "new_token_ids": new}


# ---------------------------------------------------------------------------
# 成功路径：整批写入 + 排位 / seq / 名额保留
# ---------------------------------------------------------------------------


def test_batch_correction_success_preserves_position_seq_and_quota(client: TestClient):
    rid = create_round(client, pack_len=16, min_tokens=1)

    assert submit(client, rid, "s1", [1, 2, 3]).status_code == 200
    assert submit(client, rid, "s2", [4, 5]).status_code == 200
    assert submit(client, rid, "s3", [6]).status_code == 200

    r = correct(client, rid, [
        correction_item("s1", [1, 2, 3], [10, 11, 12, 13]),   # 3 -> 4
        correction_item("s3", [6], [60, 61]),                 # 1 -> 2
    ])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "corrected"
    assert body["applied"] is True
    assert body["correction_count"] == 2
    assert body["queued_samples"] == 3
    assert body["queued_token_count"] == 4 + 2 + 2  # s1 新长4, s2=2, s3 新长2
    assert body["inflight_sample_count"] == 3       # 样本数没变 -> 已占名额保留
    assert body["max_unconfirmed_samples"] == 10

    by_id = {c["sample_id"]: c for c in body["corrections"]}
    assert by_id["s1"] == {
        "sample_id": "s1", "seq": 1, "queue_position": 0,
        "old_length": 3, "new_length": 4,
    }
    assert by_id["s3"] == {
        "sample_id": "s3", "seq": 3, "queue_position": 2,
        "old_length": 1, "new_length": 2,
    }

    info = client.get(f"/rounds/{rid}").json()
    assert info["queued_samples"] == 3
    assert info["queued_token_count"] == 8
    assert info["inflight_sample_count"] == 3
    assert info["outstanding_package_no"] is None

    # 封包仍按原规则（强制队首 + 最小填充 DP），但内容已是更正后的序列；
    # 队列排位顺序 s1,s2,s3 不变，span 中的 seq 仍为提交序号 1,2,3。
    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["package_no"] == 1
    assert [s["sample_id"] for s in pkg["samples"]] == ["s1", "s2", "s3"]
    assert [s["seq"] for s in pkg["samples"]] == [1, 2, 3]
    assert pkg["token_ids"] == [
        10, 11, 12, 13,   # s1 更正后
        4, 5,             # s2 未改
        60, 61,           # s3 更正后
        0, 0, 0, 0, 0, 0, 0, 0,  # 补齐到 16
    ]
    assert pkg["real_token_count"] == 8
    assert pkg["padding_count"] == 8

    ack = client.post(f"/rounds/{rid}/packages/1/ack").json()
    assert ack["advanced"] is True
    assert ack["released_sample_count"] == 3
    assert ack["inflight_sample_count"] == 0


def test_correction_with_equal_old_and_new_is_accepted(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1)
    submit(client, rid, "same", [7, 8, 9])
    r = correct(client, rid, [correction_item("same", [7, 8, 9], [7, 8, 9])])
    assert r.status_code == 200, r.text
    assert r.json()["corrections"][0]["old_length"] == 3
    assert r.json()["corrections"][0]["new_length"] == 3


# ---------------------------------------------------------------------------
# 整批拒绝：旧序列不符
# ---------------------------------------------------------------------------


def test_old_sequence_mismatch_rejects_whole_batch_and_keeps_original(client: TestClient):
    rid = create_round(client, pack_len=16, min_tokens=1)
    submit(client, rid, "s1", [1, 2, 3])
    submit(client, rid, "s2", [4, 5])

    r = correct(client, rid, [
        correction_item("s1", [9, 9, 9], [7, 7]),       # 旧序列故意写错
        correction_item("s2", [4, 5], [40, 50, 51]),    # 这条本身合法
    ])
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert err["code"] == "correction_batch_rejected"
    details = err["details"]
    assert details["applied"] is False
    assert details["correction_count"] == 2
    assert details["failure_count"] == 1
    failure = details["failures"][0]
    assert failure["sample_id"] == "s1"
    assert failure["reason"] == "old_sequence_mismatch"
    assert failure["submitted_old_token_ids"] == [9, 9, 9]
    assert failure["current_token_ids"] == [1, 2, 3]

    # 整批保留原状：s2 的新序列也没有写入，封包内容为原始序列。
    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert [s["sample_id"] for s in pkg["samples"]] == ["s1", "s2"]
    assert pkg["token_ids"][:5] == [1, 2, 3, 4, 5]
    client.post(f"/rounds/{rid}/packages/1/ack")


# ---------------------------------------------------------------------------
# 任务点名场景 ②：目标先封包 -> 整批退回，其余样本原样保留
# ---------------------------------------------------------------------------


def test_target_sealed_first_causes_whole_batch_rollback(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1, claim_wait_seconds=0.2)

    # t-full 长度恰好等于 pack_len：任何 claim 都会以“零填充”立即封包。
    assert submit(client, rid, "t-full", [1, 2, 3, 4, 5, 6, 7, 8]).status_code == 200
    # q-queued 留在队列里，尚未被封包。
    assert submit(client, rid, "q-queued", [9, 9]).status_code == 200

    pkg1 = client.get(f"/rounds/{rid}/claim")
    assert pkg1.status_code == 200, pkg1.text
    p1 = pkg1.json()
    assert p1["package_no"] == 1
    assert [s["sample_id"] for s in p1["samples"]] == ["t-full"]
    assert p1["token_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert p1["padding_count"] == 0

    # 生产端发起整批更正：一条目标已在未确认包 1 中，另一条目标仍待领。
    r = correct(client, rid, [
        correction_item("t-full", list(range(1, 9)), [8, 7, 6, 5, 4, 3, 2, 1]),
        correction_item("q-queued", [9, 9], [99, 99, 99]),
    ])
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert err["code"] == "correction_batch_rejected"
    details = err["details"]
    assert details["applied"] is False
    assert details["failure_count"] == 1
    failure = details["failures"][0]
    assert failure["sample_id"] == "t-full"
    assert failure["reason"] == "sample_not_queued"
    assert failure["package_no"] == 1
    assert failure["package_id"] == f"{rid}-p0001"
    assert failure["currently_outstanding"] is True
    # 合法的 q-queued 没有出现在失败列表里，但因整批原子性同样不得写入。
    assert all(f["sample_id"] != "q-queued" for f in details["failures"])

    # 查包：原包体保持原样。
    fetched = client.get(f"/rounds/{rid}/packages/1")
    assert fetched.status_code == 200
    assert fetched.json()["token_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]

    # 重领：照常返回同一个原包（replayed），训练端仍凭原包号 1 确认。
    replay = client.get(f"/rounds/{rid}/claim").json()
    assert replay["package_no"] == 1
    assert replay["replayed"] is True
    assert replay["token_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]

    ack = client.post(f"/rounds/{rid}/packages/1/ack").json()
    assert ack["advanced"] is True
    assert ack["released_sample_count"] == 1

    # 包 1 确认后，q-queued 才被封包：内容必须仍是旧序列 [9,9]，
    # 证明被退回批次中对它的新序列 [99,99,99] 没有生效。
    pkg2 = client.get(f"/rounds/{rid}/claim")
    assert pkg2.status_code == 200, pkg2.text
    p2 = pkg2.json()
    assert p2["package_no"] == 2
    assert [s["sample_id"] for s in p2["samples"]] == ["q-queued"]
    assert p2["token_ids"] == [9, 9, 0, 0, 0, 0, 0, 0]
    client.post(f"/rounds/{rid}/packages/2/ack")

    client.post(f"/rounds/{rid}/finish")
    ended = client.get(f"/rounds/{rid}/claim")
    assert ended.status_code == 410
    assert ended.json()["status"] == "ended"


# ---------------------------------------------------------------------------
# 编号未知 / 批内重复 / 新序列违规
# ---------------------------------------------------------------------------


def test_unknown_sample_id_reported_and_batch_not_applied(client: TestClient):
    rid = create_round(client)
    submit(client, rid, "a", [1])

    r = correct(client, rid, [
        correction_item("ghost", [1], [2]),
        correction_item("a", [1], [11]),
    ])
    assert r.status_code == 409
    failures = r.json()["error"]["details"]["failures"]
    assert len(failures) == 1
    assert failures[0]["sample_id"] == "ghost"
    assert failures[0]["reason"] == "sample_unknown"

    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["token_ids"][0] == 1  # a 的更正未生效
    client.post(f"/rounds/{rid}/packages/1/ack")


def test_duplicate_sample_id_within_batch_rejected(client: TestClient):
    rid = create_round(client)
    submit(client, rid, "a", [1, 2])

    r = correct(client, rid, [
        correction_item("a", [1, 2], [3, 4]),
        correction_item("a", [1, 2], [5, 6]),
    ])
    assert r.status_code == 409, r.text
    details = r.json()["error"]["details"]
    assert details["applied"] is False
    reasons = [(f["sample_id"], f["reason"]) for f in details["failures"]]
    assert ("a", "duplicate_in_batch") in reasons

    info = client.get(f"/rounds/{rid}").json()
    assert info["queued_samples"] == 1
    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["token_ids"][:2] == [1, 2]
    client.post(f"/rounds/{rid}/packages/1/ack")


def test_new_sequence_longer_than_pack_len_rejected_atomically(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1)
    submit(client, rid, "s1", [1, 2])
    submit(client, rid, "s2", [3])

    r = correct(client, rid, [
        correction_item("s1", [1, 2], list(range(9))),   # 新长度 9 > 8
        correction_item("s2", [3], [30, 31]),            # 合法
    ])
    assert r.status_code == 409, r.text
    failure = r.json()["error"]["details"]["failures"][0]
    assert failure["sample_id"] == "s1"
    assert failure["reason"] == "new_sequence_too_long"
    assert failure["new_length"] == 9
    assert failure["pack_len"] == 8

    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["token_ids"][:3] == [1, 2, 3]  # 两条都保持原样
    client.post(f"/rounds/{rid}/packages/1/ack")


def test_correction_on_unknown_round_404(client: TestClient):
    r = correct(client, "no-such-round", [correction_item("a", [1], [2])])
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "round_not_found"


# ---------------------------------------------------------------------------
# 已封包 / 未确认期间更正队列中其他样本：原包体与原包号确认不受影响
# ---------------------------------------------------------------------------


def test_correct_queued_sample_while_other_package_outstanding(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1)
    submit(client, rid, "p1-sample", [1, 2, 3, 4])
    pkg1 = client.get(f"/rounds/{rid}/claim").json()
    assert pkg1["package_no"] == 1

    # 包 1 未确认期间，生产端继续交样 s2（占配额但未封包）。
    assert submit(client, rid, "s2", [5, 6]).status_code == 200

    r = correct(client, rid, [correction_item("s2", [5, 6], [50, 60, 61])])
    assert r.status_code == 200, r.text
    assert r.json()["inflight_sample_count"] == 2  # 包1内1条 + 队列1条

    # 查包 1：原包体不变。
    fetched = client.get(f"/rounds/{rid}/packages/1").json()
    assert fetched["token_ids"] == [1, 2, 3, 4, 0, 0, 0, 0]

    # 重领：仍返回原包 1（replayed），内容一致。
    replay = client.get(f"/rounds/{rid}/claim").json()
    assert replay["package_no"] == 1
    assert replay["replayed"] is True
    assert replay["token_ids"] == [1, 2, 3, 4, 0, 0, 0, 0]

    # 训练端仍凭原包号 1 确认，只释放包 1 内的 1 个样本。
    ack = client.post(f"/rounds/{rid}/packages/1/ack").json()
    assert ack["advanced"] is True
    assert ack["released_sample_count"] == 1
    assert ack["inflight_sample_count"] == 1
    assert ack["outstanding_package_no"] is None

    # 下一包封出更正后的 s2。
    pkg2 = client.get(f"/rounds/{rid}/claim").json()
    assert pkg2["package_no"] == 2
    assert [s["sample_id"] for s in pkg2["samples"]] == ["s2"]
    assert pkg2["token_ids"] == [50, 60, 61, 0, 0, 0, 0, 0]
    client.post(f"/rounds/{rid}/packages/2/ack")


# ---------------------------------------------------------------------------
# 别名：路径 /corrections 与请求体键 items
# ---------------------------------------------------------------------------


def test_alias_path_and_items_body_key(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1)
    submit(client, rid, "a", [1, 2])

    # 路径别名 + 主键 corrections
    r1 = client.post(
        f"/rounds/{rid}/corrections",
        json={"corrections": [correction_item("a", [1, 2], [9, 9])]},
    )
    assert r1.status_code == 200, r1.text

    # 主路径 + 别名键 items
    r2 = client.post(
        f"/rounds/{rid}/samples/correct",
        json={"items": [correction_item("a", [9, 9], [8, 8, 8])]},
    )
    assert r2.status_code == 200, r2.text

    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["token_ids"] == [8, 8, 8, 0, 0, 0, 0, 0]
    client.post(f"/rounds/{rid}/packages/1/ack")


def test_alternative_field_keys_and_plural_path_alias(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1)
    submit(client, rid, "a", [1, 2])

    # 复数路径 + 短字段名别名（id / old / new）。
    r = client.post(
        f"/rounds/{rid}/samples/corrections",
        json={"corrections": [{"id": "a", "old": [1, 2], "new": [3, 4]}]},
    )
    assert r.status_code == 200, r.text

    # old_tokens/new_tokens 别名键。
    r2 = client.post(
        f"/rounds/{rid}/samples/correct",
        json={"corrections": [{"sample_id": "a", "old_tokens": [3, 4],
                               "new_tokens": [5, 6, 7]}]},
    )
    assert r2.status_code == 200, r2.text

    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["token_ids"] == [5, 6, 7, 0, 0, 0, 0, 0]
    client.post(f"/rounds/{rid}/packages/1/ack")


# ---------------------------------------------------------------------------
# 请求结构校验（FastAPI/Pydantic 422，与提交样本的约束一致）
# ---------------------------------------------------------------------------


def test_correction_request_shape_validation(client: TestClient):
    rid = create_round(client)

    assert client.post(f"/rounds/{rid}/samples/correct", json={"corrections": []}).status_code == 422

    assert client.post(
        f"/rounds/{rid}/samples/correct",
        json={"corrections": [{"sample_id": "a", "old_token_ids": [1]}]},  # 缺 new
    ).status_code == 422

    assert client.post(
        f"/rounds/{rid}/samples/correct",
        json={"corrections": [
            {"sample_id": "a", "old_token_ids": [-1, 2], "new_token_ids": [1]}
        ]},
    ).status_code == 422

    # 非整数 token（字符串）在结构校验阶段 422；
    # 注：JSON true 会被 Pydantic 按 int 宽松 coercion 为 1，与 POST /samples 行为一致。
    assert client.post(
        f"/rounds/{rid}/samples/correct",
        json={"corrections": [
            {"sample_id": "a", "old_token_ids": ["x"], "new_token_ids": [1]}
        ]},
    ).status_code == 422

    assert client.post(
        f"/rounds/{rid}/samples/correct",
        json={"corrections": "not-a-list"},
    ).status_code == 422


# ---------------------------------------------------------------------------
# 任务点名场景 ①：更正唤醒正在等待的领包，按更正后队列重新判定封包
# ---------------------------------------------------------------------------


def test_correction_wakes_waiting_claim_and_seals_corrected_sequence():
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            rid = new_round_id("corrwake")
            r = await ac.post("/rounds", json={
                "round_id": rid,
                "pack_len": 32,
                "min_tokens": 30,            # 旧序列长度 6 永远达不到，claim 必须等
                "claim_wait_seconds": 2.0,
                "max_unconfirmed_samples": 10,
            })
            assert r.status_code == 200, r.text

            r = await ac.post(
                f"/rounds/{rid}/samples",
                json={"sample_id": "fixme", "token_ids": [1] * 6},
            )
            assert r.status_code == 200, r.text

            claim_task = asyncio.create_task(ac.get(f"/rounds/{rid}/claim"))
            await asyncio.sleep(0.5)  # 领包已进入“未达期望量，等待新/更正”状态

            # 把长度 6 的错误分词更正为长度 30 的正确序列：达到 min_tokens，
            # 且长度 ≤ pack_len=32 -> 更正写入并 notify 唤醒 claim。
            corr = await ac.post(
                f"/rounds/{rid}/samples/correct",
                json={"corrections": [
                    {"sample_id": "fixme",
                     "old_token_ids": [1] * 6,
                     "new_token_ids": [7] * 30}
                ]},
            )
            assert corr.status_code == 200, corr.text
            cbody = corr.json()
            assert cbody["correction_count"] == 1
            assert cbody["corrections"][0]["old_length"] == 6
            assert cbody["corrections"][0]["new_length"] == 30
            assert cbody["queued_token_count"] == 30

            resp = await claim_task
            assert resp.status_code == 200, resp.text
            pkg = resp.json()
            assert pkg["status"] == "package"
            assert pkg["package_no"] == 1
            assert [s["sample_id"] for s in pkg["samples"]] == ["fixme"]
            # 封的是更正后的新序列（30 个 7）+ 2 个补齐 0。
            assert pkg["token_ids"] == [7] * 30 + [0, 0]
            assert pkg["real_token_count"] == 30
            assert pkg["padding_count"] == 2
            assert pkg["wait_ms"] >= 350, pkg["wait_ms"]  # 确实经历了等待/唤醒

            ack = await ac.post(f"/rounds/{rid}/packages/1/ack")
            assert ack.json()["advanced"] is True
            await ac.post(f"/rounds/{rid}/finish")
            ended = await ac.get(f"/rounds/{rid}/claim")
            assert ended.status_code == 410

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 共存：等待中的 claim 被更正唤醒后，与期间新提交的样本一起按原规则封包
# ---------------------------------------------------------------------------


def test_correction_and_late_submission_reshape_waiting_package():
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            rid = new_round_id("corrcoexist")
            r = await ac.post("/rounds", json={
                "round_id": rid,
                "pack_len": 32,
                "min_tokens": 30,
                "claim_wait_seconds": 2.0,
                "max_unconfirmed_samples": 20,
            })
            assert r.status_code == 200, r.text

            await ac.post(
                f"/rounds/{rid}/samples",
                json={"sample_id": "h", "token_ids": [1] * 6},   # 队首旧长 6
            )

            claim_task = asyncio.create_task(ac.get(f"/rounds/{rid}/claim"))
            await asyncio.sleep(0.4)

            # 生产端更正队首：6 -> 10。
            corr = await ac.post(
                f"/rounds/{rid}/samples/correct",
                json={"corrections": [
                    {"sample_id": "h", "old_token_ids": [1] * 6,
                     "new_token_ids": [1] * 10}
                ]},
            )
            assert corr.status_code == 200, corr.text

            # 校验/更正期间生产端照常交样：晚到 B 长度 20。
            late = await ac.post(
                f"/rounds/{rid}/samples",
                json={"sample_id": "B-late", "token_ids": [2] * 20},
            )
            assert late.status_code == 200, late.text

            resp = await claim_task
            assert resp.status_code == 200, resp.text
            pkg = resp.json()
            assert [s["sample_id"] for s in pkg["samples"]] == ["h", "B-late"]
            assert pkg["token_ids"] == [1] * 10 + [2] * 20 + [0, 0]
            assert pkg["padding_count"] == 2
            assert pkg["real_token_count"] == 30

            await ac.post(f"/rounds/{rid}/packages/{pkg['package_no']}/ack")
            await ac.post(f"/rounds/{rid}/finish")
            assert (await ac.get(f"/rounds/{rid}/claim")).status_code == 410

    asyncio.run(scenario())
