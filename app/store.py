"""轮次内存状态与打包编排（asyncio 单进程）。

一致性要点
----------
* 每个轮次一把 ``lock`` 保护队列/包状态，一把 ``claim_lock`` 串行化领包编排，
  保证同一轮次任意时刻至多有一个“已交付未确认”的包（``outstanding``）。
* 领包时若已有 outstanding，直接返回原包（重领），不重新选样、不生成新包号。
* ack 只在确认号恰好等于当前 outstanding 包号时清除 outstanding 并释放样本名额；
  对已确认包的重复 ack 是幂等 no-op，不会触碰更新的 outstanding，也不推进包号。
* “未确认样本数”= 待打包队列样本数 + outstanding 包内样本数；
  ack 后该包样本才移出计数，形成生产端背压配额。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .packing import Sample, build_package, select_combo


# ---------------------------------------------------------------------------
# 领域异常（由 main 映射为 HTTP 响应）
# ---------------------------------------------------------------------------


class PackApiError(Exception):
    code: str = "pack_api_error"
    status_code: int = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class RoundNotFound(PackApiError):
    code = "round_not_found"
    status_code = 404


class PackageNotFound(PackApiError):
    code = "package_not_found"
    status_code = 404


class DuplicateSample(PackApiError):
    code = "duplicate_sample_id"
    status_code = 409


class RoundAlreadyFinished(PackApiError):
    code = "round_finished"
    status_code = 409


class QuotaExceeded(PackApiError):
    code = "unconfirmed_quota_exceeded"
    status_code = 409


class SampleTooLong(PackApiError):
    code = "sample_too_long"
    status_code = 422


class CorrectionBatchRejected(PackApiError):
    """整批更正存在校验失败条目：一条都不写入，失败明细见 details.failures。"""

    code = "correction_batch_rejected"
    status_code = 409


# 更正逐条失败原因码（写入 error.details.failures[].reason）。
CORRECTION_DUPLICATE_IN_BATCH = "duplicate_in_batch"
CORRECTION_SAMPLE_UNKNOWN = "sample_unknown"
CORRECTION_SAMPLE_NOT_QUEUED = "sample_not_queued"
CORRECTION_OLD_SEQUENCE_MISMATCH = "old_sequence_mismatch"
CORRECTION_NEW_EMPTY = "new_sequence_empty"
CORRECTION_NEW_NOT_INTEGER = "new_sequence_not_integer"
CORRECTION_NEW_NEGATIVE = "new_sequence_negative"
CORRECTION_NEW_TOO_LONG = "new_sequence_too_long"


def check_new_correction_tokens(
    tokens: list[int], pack_len: int
) -> tuple[str, str, dict[str, Any]] | None:
    """按与 ``POST /samples`` 相同的交样规则校验新序列。

    全部合法返回 ``None``；否则返回 ``(reason, message, extra_details)``。
    Pydantic 模型已在入口拦掉大部分结构问题，这里保留业务级与直接调用
    store 时的防御性校验（尤其是依赖轮次配置的长度上限）。
    """
    if len(tokens) == 0:
        return (
            CORRECTION_NEW_EMPTY,
            "新序列不能为空（交样规则要求至少 1 个 token）",
            {"new_length": 0, "pack_len": pack_len},
        )
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int):
            return (
                CORRECTION_NEW_NOT_INTEGER,
                "新序列必须全部为整数 token ID",
                {"offending_token": token},
            )
        if token < 0:
            return (
                CORRECTION_NEW_NEGATIVE,
                "新序列不允许负数 token ID",
                {"offending_token": token},
            )
    if len(tokens) > pack_len:
        return (
            CORRECTION_NEW_TOO_LONG,
            f"新序列长度 {len(tokens)} 超过填包长 {pack_len}（样本须整条入包）",
            {"new_length": len(tokens), "pack_len": pack_len},
        )
    return None


class ClaimEnded(Exception):
    """领包时轮次已结束且无待领包（HTTP 410）。"""

    def __init__(self, round_id: str, package_count: int, acked_count: int):
        self.round_id = round_id
        self.package_count = package_count
        self.acked_count = acked_count


class ClaimTemporarilyEmpty(Exception):
    """等待窗口内始终没有样本（HTTP 200 + status=empty）。"""

    def __init__(
        self,
        round_id: str,
        waited_ms: float,
        claim_wait_seconds: float,
        queued_samples: int = 0,
    ):
        self.round_id = round_id
        self.waited_ms = waited_ms
        self.claim_wait_seconds = claim_wait_seconds
        self.queued_samples = queued_samples


# ---------------------------------------------------------------------------
# 配置与运行时对象
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundConfig:
    pack_len: int
    min_tokens: int
    claim_wait_seconds: float
    max_unconfirmed_samples: int
    pad_token_id: int = 0


@dataclass
class Package:
    no: int
    round_id: str
    samples: list[Sample]
    payload: dict[str, Any]
    pack_len: int
    pad_token_id: int
    created_monotonic: float
    sealed_at_iso: str
    wait_ms: float
    acked: bool = False
    acked_at_iso: str | None = None
    reclaim_count: int = 0

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def to_response(self, replayed: bool) -> dict[str, Any]:
        return {
            **self.payload,
            "status": "package",
            "round_id": self.round_id,
            "package_no": self.no,
            "package_id": f"{self.round_id}-p{self.no:04d}",
            "replayed": replayed,
            "reclaim_count": self.reclaim_count,
            "pack_len": self.pack_len,
            "pad_token_id": self.pad_token_id,
            "wait_ms": round(self.wait_ms, 3),
            "sealed_at": self.sealed_at_iso,
            "sample_count": self.sample_count,
        }


@dataclass
class Round:
    id: str
    config: RoundConfig
    name: str | None = None
    created_at_iso: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    claim_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cond: asyncio.Condition = field(init=False)

    queue: list[Sample] = field(default_factory=list)
    known_sample_ids: set[str] = field(default_factory=set)
    packages: dict[int, Package] = field(default_factory=dict)
    outstanding: Package | None = None
    finished: bool = False
    next_package_no: int = 1
    seq_counter: int = 0

    def __post_init__(self) -> None:
        # Condition 复用同一把锁，notify 必须在持有 lock 时调用。
        self.cond = asyncio.Condition(self.lock)

    def inflight_sample_count(self) -> int:
        return len(self.queue) + (len(self.outstanding.samples) if self.outstanding else 0)

    def info(self) -> dict[str, Any]:
        queued_tokens = sum(s.length for s in self.queue)
        acked = sum(1 for p in self.packages.values() if p.acked)
        return {
            "round_id": self.id,
            "name": self.name,
            "pack_len": self.config.pack_len,
            "min_tokens": self.config.min_tokens,
            "claim_wait_seconds": self.config.claim_wait_seconds,
            "max_unconfirmed_samples": self.config.max_unconfirmed_samples,
            "pad_token_id": self.config.pad_token_id,
            "finished": self.finished,
            "created_at": self.created_at_iso,
            "queued_samples": len(self.queue),
            "queued_token_count": queued_tokens,
            "package_count": len(self.packages),
            "acked_package_count": acked,
            "outstanding_package_no": self.outstanding.no if self.outstanding else None,
            "inflight_sample_count": self.inflight_sample_count(),
            "unconfirmed_sample_limit": self.config.max_unconfirmed_samples,
        }


class RoundStore:
    """进程内轮次存储（单训练端场景，单 uvicorn 进程即可）。"""

    def __init__(self) -> None:
        self._rounds: dict[str, Round] = {}
        self._registry_lock = asyncio.Lock()

    async def create_round(
        self,
        config: RoundConfig,
        round_id: str | None = None,
        name: str | None = None,
    ) -> Round:
        rid = round_id or f"r{uuid.uuid4().hex[:12]}"
        async with self._registry_lock:
            if rid in self._rounds:
                raise PackApiError(
                    f"轮次 {rid!r} 已存在",
                    code="round_id_conflict",
                    status_code=409,
                )
            round_obj = Round(id=rid, config=config, name=name)
            self._rounds[rid] = round_obj
        return round_obj

    def get_round(self, round_id: str) -> Round:
        round_obj = self._rounds.get(round_id)
        if round_obj is None:
            raise RoundNotFound(f"轮次 {round_id!r} 不存在", {"round_id": round_id})
        return round_obj

    def list_rounds(self) -> list[dict[str, Any]]:
        return [r.info() for r in sorted(self._rounds.values(), key=lambda r: r.created_at_iso)]

    # ------------------------------------------------------------------
    # 生产端
    # ------------------------------------------------------------------

    async def add_sample(
        self,
        round_id: str,
        sample_id: str | None,
        token_ids: list[int],
    ) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            if round_obj.finished:
                raise RoundAlreadyFinished(
                    "轮次已报送完成，不能再提交样本",
                    {"round_id": round_id},
                )

            round_obj.seq_counter += 1
            seq = round_obj.seq_counter
            sid = sample_id or f"auto-{seq}"

            if sid in round_obj.known_sample_ids:
                raise DuplicateSample(
                    f"样本编号 {sid!r} 在轮次 {round_id!r} 中已存在",
                    {"round_id": round_id, "sample_id": sid},
                )

            length = len(token_ids)
            if length > round_obj.config.pack_len:
                raise SampleTooLong(
                    f"样本 {sid!r} 长度 {length} 超过填包长 "
                    f"{round_obj.config.pack_len}（样本须整条入包）",
                    {
                        "round_id": round_id,
                        "sample_id": sid,
                        "sample_length": length,
                        "pack_len": round_obj.config.pack_len,
                    },
                )

            inflight = round_obj.inflight_sample_count()
            limit = round_obj.config.max_unconfirmed_samples
            if inflight + 1 > limit:
                raise QuotaExceeded(
                    f"未确认样本数上限 {limit} 已达（当前 {inflight}），拒收新样本；"
                    "请训练端凭包号确认后再提交",
                    {
                        "round_id": round_id,
                        "limit": limit,
                        "current_inflight": inflight,
                        "attempted_sample_id": sid,
                    },
                )

            sample = Sample(sample_id=sid, seq=seq, token_ids=tuple(token_ids))
            round_obj.queue.append(sample)
            round_obj.known_sample_ids.add(sid)
            # 唤醒正在凑包等待的领包请求；等待期间照常接样。
            round_obj.cond.notify_all()

            return {
                "status": "accepted",
                "round_id": round_id,
                "sample_id": sid,
                "seq": seq,
                "length": length,
                "queued_samples": len(round_obj.queue),
                "inflight_sample_count": round_obj.inflight_sample_count(),
                "max_unconfirmed_samples": limit,
            }

    async def correct_samples(
        self,
        round_id: str,
        items: list[tuple[str, list[int], list[int]]],
    ) -> dict[str, Any]:
        """成批原子更正待领样本的 token 序列。

        契约（对应任务要求）：

        * 每条给出 ``(sample_id, old_token_ids, new_token_ids)``；同批编号互不重复。
        * 写入前在轮次锁内一次性校验全部条目：目标必须**仍在待领队列**
          （已封包/不存在分别回报）、旧序列必须与当前序列逐 token 相符、
          新序列必须符合交样规则（非空、非负整数、长度 ≤ pack_len）。
        * 任一失败：抛 ``CorrectionBatchRejected``，details.failures 逐条给出
          样本编号/原因/上下文，**整批不写入**，队列排位与名额完全不变。
        * 全部通过：在队列原下标原位替换为新的 ``Sample``（保留 sample_id、
          seq 与排位；样本数不变故已占名额不变），随后 ``notify_all``
          唤醒正在 Condition 上凑包等待的 claim——醒来后按更正后的队列
          重新选组合、重新判断封包条件。
        * 已封包的包（含 outstanding 与历史包）载荷不可变，查包/重领/
          凭原包号 ack 的路径完全不受更正影响。

        临界区内没有 await 挂起点，与并发提交、领包封包串行化；
        校验期间其他协程只会在锁上短暂等待，生产端交样与训练端封包
        按原规则继续。
        """
        round_obj = self.get_round(round_id)
        pack_len = round_obj.config.pack_len
        limit = round_obj.config.max_unconfirmed_samples

        async with round_obj.lock:
            failures: list[dict[str, Any]] = []

            # 1) 批内编号唯一性：同批编号互不重复。
            first_seen: dict[str, int] = {}
            duplicate_ids: set[str] = set()
            for index, (sid, _old, _new) in enumerate(items):
                if sid in first_seen:
                    duplicate_ids.add(sid)
                    failures.append(
                        {
                            "index": index,
                            "sample_id": sid,
                            "reason": CORRECTION_DUPLICATE_IN_BATCH,
                            "message": (
                                f"样本编号 {sid!r} 在同一批更正中重复："
                                f"第 {first_seen[sid] + 1} 条与第 {index + 1} 条"
                            ),
                        }
                    )
                else:
                    first_seen[sid] = index

            # 当前待领队列下标；以及每个编号已落入的封包（用于回报“已先封包”）。
            queue_index = {sample.sample_id: i for i, sample in enumerate(round_obj.queue)}
            packaged_at: dict[str, Package] = {}
            for pkg in round_obj.packages.values():
                for sample in pkg.samples:
                    packaged_at.setdefault(sample.sample_id, pkg)

            # 2) 逐条校验；planned 记录通过条目的原位写入计划。
            planned: list[tuple[int, Sample, tuple[int, ...]]] = []

            for index, (sid, old_tokens, new_tokens) in enumerate(items):
                if sid in duplicate_ids:
                    # 重复编号已记录失败，不再对同一目标重复校验。
                    continue

                idx = queue_index.get(sid)
                if idx is None:
                    pkg = packaged_at.get(sid)
                    if pkg is not None:
                        is_outstanding = (
                            round_obj.outstanding is not None
                            and round_obj.outstanding.no == pkg.no
                        )
                        failures.append(
                            {
                                "index": index,
                                "sample_id": sid,
                                "reason": CORRECTION_SAMPLE_NOT_QUEUED,
                                "message": (
                                    f"样本 {sid!r} 已封入包 {pkg.no}"
                                    f"（package_id={round_id}-p{pkg.no:04d}），"
                                    "不在待领队列中，不能更正；已封包体保持原样，"
                                    "训练端仍凭原包号确认"
                                ),
                                "package_no": pkg.no,
                                "package_id": f"{round_id}-p{pkg.no:04d}",
                                "currently_outstanding": is_outstanding,
                            }
                        )
                    elif sid in round_obj.known_sample_ids:
                        failures.append(
                            {
                                "index": index,
                                "sample_id": sid,
                                "reason": CORRECTION_SAMPLE_NOT_QUEUED,
                                "message": (
                                    f"样本 {sid!r} 已离开待领队列（不在当前队列），不能更正"
                                ),
                            }
                        )
                    else:
                        failures.append(
                            {
                                "index": index,
                                "sample_id": sid,
                                "reason": CORRECTION_SAMPLE_UNKNOWN,
                                "message": f"轮次 {round_id!r} 中不存在样本编号 {sid!r}",
                            }
                        )
                    continue

                current = round_obj.queue[idx]

                # 旧序列必须与服务端当前序列逐 token 相符（乐观并发核对）。
                if list(old_tokens) != list(current.token_ids):
                    failures.append(
                        {
                            "index": index,
                            "sample_id": sid,
                            "reason": CORRECTION_OLD_SEQUENCE_MISMATCH,
                            "message": (
                                f"样本 {sid!r} 的旧序列与服务端当前序列不一致，"
                                "请以查包/轮次状态中的最新序列为准后重试"
                            ),
                            "submitted_old_token_ids": list(old_tokens),
                            "current_token_ids": list(current.token_ids),
                            "current_length": current.length,
                        }
                    )
                    continue

                # 新序列必须符合交样规则（与 POST /samples 同一套约束）。
                invalid = check_new_correction_tokens(new_tokens, pack_len)
                if invalid is not None:
                    reason, message, extra = invalid
                    failures.append(
                        {
                            "index": index,
                            "sample_id": sid,
                            "reason": reason,
                            "message": message,
                            **extra,
                        }
                    )
                    continue

                planned.append((idx, current, tuple(new_tokens)))

            # 3) 任一失败：整批拒绝，不做任何写入。
            if failures:
                raise CorrectionBatchRejected(
                    f"整批更正未生效：{len(failures)} 条校验未通过"
                    f"（共 {len(items)} 条），整批保持原状",
                    {
                        "round_id": round_id,
                        "correction_count": len(items),
                        "applied": False,
                        "failure_count": len(failures),
                        "failures": failures,
                    },
                )

            # 4) 全部通过：原位替换。下标、sample_id、seq 均不变，
            #    队列长度与 outstanding 不变 -> 排位与已占名额保留。
            applied_items: list[dict[str, Any]] = []
            for idx, current, new_tokens in planned:
                round_obj.queue[idx] = Sample(
                    sample_id=current.sample_id,
                    seq=current.seq,
                    token_ids=new_tokens,
                )
                applied_items.append(
                    {
                        "sample_id": current.sample_id,
                        "seq": current.seq,
                        "queue_position": idx,
                        "old_length": current.length,
                        "new_length": len(new_tokens),
                    }
                )

            # 5) 唤醒等待中的领包请求；它回到循环后会用更正后的队列
            #    重新 select_combo 并重新判定 min_tokens/满包/时限等封包条件。
            round_obj.cond.notify_all()

            return {
                "status": "corrected",
                "round_id": round_id,
                "applied": True,
                "correction_count": len(items),
                "corrections": applied_items,
                "queued_samples": len(round_obj.queue),
                "queued_token_count": sum(sample.length for sample in round_obj.queue),
                "inflight_sample_count": round_obj.inflight_sample_count(),
                "max_unconfirmed_samples": limit,
            }

    async def finish_round(self, round_id: str) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            already = round_obj.finished
            round_obj.finished = True
            round_obj.cond.notify_all()
            info = round_obj.info()
        info["already_finished"] = already
        return info

    # ------------------------------------------------------------------
    # 训练端：领包 / 重领 / 确认
    # ------------------------------------------------------------------

    async def claim(self, round_id: str) -> dict[str, Any]:
        round_obj = self.get_round(round_id)

        # claim_lock 串行化同一轮的领包编排，避免两个并发 claim 各封一个包。
        async with round_obj.claim_lock:
            # 已有未确认包：重领原包。
            async with round_obj.lock:
                if round_obj.outstanding is not None:
                    pkg = round_obj.outstanding
                    pkg.reclaim_count += 1
                    return pkg.to_response(replayed=True)

            loop = asyncio.get_running_loop()
            start_monotonic = loop.time()
            deadline = start_monotonic + round_obj.config.claim_wait_seconds

            # cond 复用 round_obj.lock；wait 期间释放锁，样本提交可进入。
            async with round_obj.cond:
                while True:
                    # 防御性复查（claim_lock 已保证编排串行）。
                    if round_obj.outstanding is not None:
                        pkg = round_obj.outstanding
                        pkg.reclaim_count += 1
                        return pkg.to_response(replayed=True)

                    if not round_obj.queue:
                        if round_obj.finished:
                            raise ClaimEnded(
                                round_id,
                                len(round_obj.packages),
                                sum(1 for p in round_obj.packages.values() if p.acked),
                            )
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise ClaimTemporarilyEmpty(
                                round_id,
                                waited_ms=(loop.time() - start_monotonic) * 1000.0,
                                claim_wait_seconds=round_obj.config.claim_wait_seconds,
                                queued_samples=len(round_obj.queue),
                            )
                        # asyncio.Condition.wait 本身不支持 timeout，用 wait_for 封顶。
                        try:
                            await asyncio.wait_for(round_obj.cond.wait(), timeout=remaining)
                        except asyncio.TimeoutError:
                            pass
                        continue

                    combo = select_combo(round_obj.queue, round_obj.config.pack_len)
                    real_tokens = sum(s.length for s in combo)
                    padding = round_obj.config.pack_len - real_tokens
                    now = loop.time()

                    seal_by_target = real_tokens >= round_obj.config.min_tokens
                    seal_by_full = padding == 0
                    seal_by_finish = round_obj.finished
                    seal_by_timeout = now >= deadline

                    if not (seal_by_target or seal_by_full or seal_by_finish or seal_by_timeout):
                        remaining = deadline - now
                        if remaining <= 0:
                            pass  # 到时限，用当前最优组合封包
                        else:
                            # 未达期望量：等新样本；notify 后回到循环重新选组合。
                            try:
                                await asyncio.wait_for(
                                    round_obj.cond.wait(), timeout=remaining
                                )
                            except asyncio.TimeoutError:
                                pass
                            continue

                    # 封包：从队列移除入选样本。
                    chosen_ids = {s.sample_id for s in combo}
                    round_obj.queue = [
                        s for s in round_obj.queue if s.sample_id not in chosen_ids
                    ]

                    package_no = round_obj.next_package_no
                    round_obj.next_package_no += 1

                    built = build_package(
                        combo,
                        pack_len=round_obj.config.pack_len,
                        pad_token_id=round_obj.config.pad_token_id,
                    )
                    payload = built.to_dict()

                    wait_ms = (loop.time() - start_monotonic) * 1000.0
                    package = Package(
                        no=package_no,
                        round_id=round_id,
                        samples=combo,
                        payload=payload,
                        pack_len=round_obj.config.pack_len,
                        pad_token_id=round_obj.config.pad_token_id,
                        created_monotonic=time.monotonic(),
                        sealed_at_iso=datetime.now(timezone.utc).isoformat(),
                        wait_ms=wait_ms,
                    )

                    round_obj.packages[package_no] = package
                    round_obj.outstanding = package
                    return package.to_response(replayed=False)

    async def ack(self, round_id: str, package_no: int) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            package = round_obj.packages.get(package_no)
            if package is None:
                raise PackageNotFound(
                    f"包号 {package_no} 在轮次 {round_id!r} 中不存在",
                    {"round_id": round_id, "package_no": package_no},
                )

            current = round_obj.outstanding
            if current is not None and current.no == package_no:
                # 首次确认当前未确认包：释放该包样本名额。
                package.acked = True
                package.acked_at_iso = datetime.now(timezone.utc).isoformat()
                round_obj.outstanding = None
                return {
                    "status": "acknowledged",
                    "round_id": round_id,
                    "package_no": package_no,
                    "duplicate": False,
                    "advanced": True,
                    "released_sample_count": package.sample_count,
                    "inflight_sample_count": round_obj.inflight_sample_count(),
                    "outstanding_package_no": None,
                }

            # 重复确认（包已确认，或确认的是历史包）：不推进、不释放、不动当前包。
            return {
                "status": "acknowledged",
                "round_id": round_id,
                "package_no": package_no,
                "duplicate": True,
                "advanced": False,
                "released_sample_count": 0,
                "inflight_sample_count": round_obj.inflight_sample_count(),
                "outstanding_package_no": current.no if current is not None else None,
            }

    async def get_package(self, round_id: str, package_no: int) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        package = round_obj.packages.get(package_no)
        if package is None:
            raise PackageNotFound(
                f"包号 {package_no} 在轮次 {round_id!r} 中不存在",
                {"round_id": round_id, "package_no": package_no},
            )
        return package.to_response(replayed=False)
