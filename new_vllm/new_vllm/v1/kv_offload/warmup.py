from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Literal

import msgspec

from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_offload.abstract import LoadStoreSpec, OffloadingManager
from vllm.v1.kv_offload.mediums import GPULoadStoreSpec


class WarmupAck(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    accepted: bool
    request_id: str
    scheduled_at_ms: int | None = None
    reason: str | None = None


@dataclass
class RequestWarmupMeta:
    request_id: str
    external_request_id: str | None
    generation_id: int
    finished_with_tool_call: bool
    block_hashes: list[BlockHash]
    block_ids: list[int]
    offloaded: bool
    created_at_ms: int


@dataclass
class WarmupBudget:
    max_reqs_per_step: int = 2
    max_blocks_per_step: int = 128
    max_concurrent_loads: int = 2


@dataclass
class WarmupLoadPlan:
    request_id: str
    generation_id: int
    block_hashes: list[BlockHash]
    load_spec: LoadStoreSpec
    dst_spec: GPULoadStoreSpec


@dataclass
class WarmupEntry:
    request_id: str
    generation_id: int
    execute_at_ms: int
    expire_at_ms: int
    priority: int
    state: Literal[
        "PENDING",
        "READY",
        "LOADING",
        "LOADED",
        "FAILED",
        "CANCELLED",
        "EXPIRED",
    ]
    last_error: str | None = None


class WarmupCoordinator:
    def __init__(self) -> None:
        self.warmup_entries: dict[str, WarmupEntry] = {}
        self.warmup_heap: list[tuple[int, int, str]] = []
        self.request_warmup_meta: dict[str, RequestWarmupMeta] = {}
        self._generation_by_request: dict[str, int] = {}

    def next_generation_id(self, request_id: str) -> int:
        generation_id = self._generation_by_request.get(request_id, 0) + 1
        self._generation_by_request[request_id] = generation_id
        return generation_id

    def register_request_meta(self, meta: RequestWarmupMeta) -> None:
        self.request_warmup_meta[meta.request_id] = meta
        if meta.external_request_id is not None:
            self.request_warmup_meta[meta.external_request_id] = meta

    def _drop_request_meta_aliases(self, request_id: str) -> None:
        meta = self.request_warmup_meta.pop(request_id, None)
        if meta is None:
            return
        self.request_warmup_meta.pop(meta.request_id, None)
        if meta.external_request_id is not None:
            self.request_warmup_meta.pop(meta.external_request_id, None)

    def register_warmup(
        self,
        request_id: str,
        execute_at_ms: int,
        ttl_ms: int,
        priority: int,
    ) -> WarmupAck:
        meta = self.request_warmup_meta.get(request_id)
        if meta is None:
            return WarmupAck(
                accepted=False,
                request_id=request_id,
                reason="request_meta_not_found",
            )
        if not meta.finished_with_tool_call:
            return WarmupAck(
                accepted=False,
                request_id=request_id,
                reason="not_tool_call_terminal",
            )

        expire_at_ms = execute_at_ms + ttl_ms
        entry = self.warmup_entries.get(request_id)
        if entry is None:
            entry = WarmupEntry(
                request_id=request_id,
                generation_id=meta.generation_id,
                execute_at_ms=execute_at_ms,
                expire_at_ms=expire_at_ms,
                priority=priority,
                state="PENDING",
            )
            self.warmup_entries[request_id] = entry
        elif entry.state in ("LOADING", "LOADED"):
            return WarmupAck(
                accepted=True,
                request_id=request_id,
                scheduled_at_ms=entry.execute_at_ms,
            )
        else:
            entry.execute_at_ms = min(entry.execute_at_ms, execute_at_ms)
            entry.expire_at_ms = max(entry.expire_at_ms, expire_at_ms)
            entry.priority = max(entry.priority, priority)
            entry.generation_id = meta.generation_id
            entry.state = "PENDING"
            entry.last_error = None

        heapq.heappush(
            self.warmup_heap, (entry.execute_at_ms, -entry.priority, request_id)
        )
        return WarmupAck(
            accepted=True,
            request_id=request_id,
            scheduled_at_ms=entry.execute_at_ms,
        )

    def cancel_warmup(self, request_id: str, drop_meta: bool = False) -> None:
        entry = self.warmup_entries.get(request_id)
        if entry is not None and entry.state not in ("LOADED", "FAILED", "EXPIRED"):
            entry.state = "CANCELLED"
        if drop_meta:
            self._drop_request_meta_aliases(request_id)

    def collect_ready(self, now_ms: int) -> list[WarmupEntry]:
        ready: list[WarmupEntry] = []
        while self.warmup_heap and self.warmup_heap[0][0] <= now_ms:
            _, _, req_id = heapq.heappop(self.warmup_heap)
            entry = self.warmup_entries.get(req_id)
            if entry is None or entry.state != "PENDING":
                continue
            if now_ms >= entry.expire_at_ms:
                entry.state = "EXPIRED"
                continue
            entry.state = "READY"
            ready.append(entry)
        return ready

    def build_load_plans(
        self,
        ready_entries: list[WarmupEntry],
        offloading_manager: OffloadingManager,
        budget: WarmupBudget,
        block_size_factor: int,
    ) -> list[WarmupLoadPlan]:
        plans: list[WarmupLoadPlan] = []
        req_budget = budget.max_reqs_per_step
        block_budget = budget.max_blocks_per_step
        concurrent_budget = budget.max_concurrent_loads - sum(
            1 for entry in self.warmup_entries.values() if entry.state == "LOADING"
        )
        if concurrent_budget <= 0:
            return plans

        for entry in sorted(ready_entries, key=lambda item: (-item.priority, item.execute_at_ms)):
            if req_budget <= 0 or concurrent_budget <= 0:
                break

            meta = self.request_warmup_meta.get(entry.request_id)
            if meta is None or meta.generation_id != entry.generation_id:
                entry.state = "CANCELLED"
                continue

            num_offloaded = offloading_manager.lookup(meta.block_hashes)
            if num_offloaded <= 0:
                entry.state = "LOADED"
                continue

            offloaded_hashes = meta.block_hashes[:num_offloaded]
            if len(offloaded_hashes) > block_budget:
                continue

            try:
                load_spec = offloading_manager.prepare_load(offloaded_hashes)
            except Exception as exc:
                entry.state = "FAILED"
                entry.last_error = str(exc)
                continue

            dst_block_ids = meta.block_ids[: num_offloaded * block_size_factor]
            plans.append(
                WarmupLoadPlan(
                    request_id=entry.request_id,
                    generation_id=entry.generation_id,
                    block_hashes=offloaded_hashes,
                    load_spec=load_spec,
                    dst_spec=GPULoadStoreSpec(dst_block_ids),
                )
            )
            entry.state = "LOADING"
            req_budget -= 1
            concurrent_budget -= 1
            block_budget -= len(offloaded_hashes)

        return plans

    def on_load_done(
        self,
        request_id: str,
        generation_id: int,
        block_hashes: list[BlockHash],
        offloading_manager: OffloadingManager,
    ) -> None:
        entry = self.warmup_entries.get(request_id)
        if entry is None or entry.generation_id != generation_id:
            return
        offloading_manager.complete_load(block_hashes)
        offloading_manager.touch(block_hashes)
        entry.state = "LOADED"

    def on_load_failed(
        self,
        request_id: str,
        generation_id: int,
        reason: str,
    ) -> None:
        entry = self.warmup_entries.get(request_id)
        if entry is None or entry.generation_id != generation_id:
            return
        entry.state = "FAILED"
        entry.last_error = reason

    def gc(self, now_ms: int | None = None) -> None:
        now_ms = now_ms or int(time.time() * 1000)
        for request_id, entry in list(self.warmup_entries.items()):
            if entry.state == "LOADED" and now_ms >= entry.expire_at_ms:
                entry.state = "EXPIRED"
            if entry.state in ("CANCELLED", "EXPIRED", "FAILED"):
                self._drop_request_meta_aliases(request_id)
