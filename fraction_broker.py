"""GPU fraction broker (pure bookkeeping, no real GPU access).

The broker tracks fractional GPU allocations for training tasks.  Tasks
request a fraction of a GPU (0 < f <= 1) instead of whole cards.  The
broker packs fractions onto physical cards, enforces MPS client quotas
(with a configurable oversell ratio), merges small tasks onto shared
cards, honours indivisible kernels and tensor-parallel shard groups,
and recovers allocations after cancels, migrations and node failures.

Python 3.8.2 compatible.  Thread-safe via a single re-entrant lock.
"""

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Fractions below this threshold are considered "small" and are
# preferentially merged onto cards that already carry allocations.
SMALL_TASK_THRESHOLD = 0.25

# Epsilon for float comparisons of fractions.
EPS = 1e-9


@dataclass
class Task:
    """A training task requesting fractional GPU resources.

    fraction:        total GPU fraction requested (0, 1].
    tensor_shards:   tensor-parallel degree; the fraction is split evenly
                     across this many cards on the *same* node.
    indivisible:     kernel cannot be split; must land on a single card
                     (forces tensor_shards == 1 semantics).
    strict_mps:      if True, the task only counts against the hard MPS
                     quota (no oversell slots may be used for it).
    """

    task_id: str
    fraction: float
    tensor_shards: int = 1
    indivisible: bool = False
    strict_mps: bool = False

    def __post_init__(self):
        if not 0.0 < self.fraction <= 1.0 + EPS:
            raise ValueError("fraction must be in (0, 1]")
        if self.tensor_shards < 1:
            raise ValueError("tensor_shards must be >= 1")
        if self.indivisible:
            self.tensor_shards = 1

    @property
    def per_shard_fraction(self) -> float:
        return self.fraction / self.tensor_shards


@dataclass
class GPU:
    """A physical GPU card.

    total:       total fraction capacity (normally 1.0).
    mps_quota:   hard number of MPS client slots on the card.
    oversell:    quota oversell ratio; effective slots =
                 ceil(mps_quota * oversell).  Slots beyond mps_quota are
                 "oversold" and only used by non-strict tasks.
    """

    gpu_id: str
    node: str
    total: float = 1.0
    mps_quota: int = 8
    oversell: float = 1.0
    online: bool = True
    # task_id -> (fraction, strict_mps)
    allocations: Dict[str, Tuple[float, bool]] = field(default_factory=dict)

    @property
    def used(self) -> float:
        return sum(frac for frac, _ in self.allocations.values())

    @property
    def free(self) -> float:
        return max(0.0, self.total - self.used)

    @property
    def mps_used(self) -> int:
        return len(self.allocations)

    @property
    def mps_effective_quota(self) -> int:
        import math

        return max(self.mps_quota, int(math.ceil(self.mps_quota * self.oversell)))

    def mps_hard_used(self) -> int:
        """Slots counted against the hard quota (strict tasks always,
        non-strict tasks only up to the hard quota)."""
        strict = sum(1 for _, s in self.allocations.values() if s)
        non_strict = self.mps_used - strict
        return strict + min(non_strict, max(0, self.mps_quota - strict))

    def can_host(self, fraction: float, strict_mps: bool) -> bool:
        if not self.online:
            return False
        if self.free + EPS < fraction:
            return False
        if strict_mps:
            # Strict tasks must fit inside the hard quota.
            return self.mps_hard_used() < self.mps_quota
        return self.mps_used < self.mps_effective_quota

    def is_oversold(self) -> bool:
        return self.mps_used > self.mps_quota


@dataclass
class Placement:
    task_id: str
    gpu_id: str
    fraction: float


@dataclass
class RecoveryAction:
    """A bookkeeping action emitted by the broker."""

    kind: str  # "release" | "requeue" | "migrate" | "defrag-move" | "node-offline"
    task_id: Optional[str]
    detail: str
    gpu_id: Optional[str] = None
    node: Optional[str] = None


class FractionBroker:
    """Allocates fractional GPU capacity across nodes and cards."""

    def __init__(self):
        self._lock = threading.RLock()
        self.gpus: Dict[str, GPU] = {}
        self.tasks: Dict[str, Task] = {}
        # task_id -> list of Placement
        self.placements: Dict[str, List[Placement]] = {}
        self.queue: List[str] = []  # task_ids waiting for capacity
        self.recovery_log: List[RecoveryAction] = []

    # ------------------------------------------------------------------
    # inventory
    # ------------------------------------------------------------------
    def add_gpu(self, gpu: GPU) -> None:
        with self._lock:
            if gpu.gpu_id in self.gpus:
                raise ValueError("duplicate gpu_id %r" % gpu.gpu_id)
            self.gpus[gpu.gpu_id] = gpu

    # ------------------------------------------------------------------
    # allocation
    # ------------------------------------------------------------------
    def submit(self, task: Task) -> bool:
        """Submit a task.  Returns True if placed immediately, else queued."""
        with self._lock:
            if task.task_id in self.tasks:
                raise ValueError("duplicate task_id %r" % task.task_id)
            self.tasks[task.task_id] = task
            if self._try_place(task):
                return True
            self.queue.append(task.task_id)
            return False

    def _candidate_gpus(self, task: Task) -> List[GPU]:
        cards = [g for g in self.gpus.values() if g.online]
        small = task.per_shard_fraction < SMALL_TASK_THRESHOLD
        if small:
            # Merge small tasks: prefer cards that already host tasks
            # (best-fit) to keep empty cards whole for large requests.
            cards.sort(key=lambda g: (g.mps_used == 0, g.free))
        else:
            # Best-fit: tightest fit first to limit fragmentation.
            cards.sort(key=lambda g: g.free)
        return cards

    def _try_place(self, task: Task, target_node: Optional[str] = None) -> bool:
        need = task.per_shard_fraction
        if task.tensor_shards == 1:
            for gpu in self._candidate_gpus(task):
                if target_node and gpu.node != target_node:
                    continue
                if gpu.can_host(need, task.strict_mps):
                    self._assign(task, gpu, need)
                    return True
            return False
        # Tensor-parallel: all shards must land on one node.
        by_node: Dict[str, List[GPU]] = {}
        for gpu in self.gpus.values():
            if gpu.online and (target_node is None or gpu.node == target_node):
                by_node.setdefault(gpu.node, []).append(gpu)
        for node in sorted(by_node):
            cards = by_node[node]
            cards.sort(key=lambda g: g.free)
            chosen = []
            for gpu in cards:
                if gpu.can_host(need, task.strict_mps):
                    chosen.append(gpu)
                    if len(chosen) == task.tensor_shards:
                        break
            if len(chosen) == task.tensor_shards:
                for gpu in chosen:
                    self._assign(task, gpu, need)
                return True
        return False

    def _assign(self, task: Task, gpu: GPU, fraction: float) -> None:
        gpu.allocations[task.task_id] = (fraction, task.strict_mps)
        self.placements.setdefault(task.task_id, []).append(
            Placement(task.task_id, gpu.gpu_id, fraction)
        )

    def _release(self, task_id: str, reason: str) -> List[RecoveryAction]:
        actions = []
        for pl in self.placements.pop(task_id, []):
            gpu = self.gpus[pl.gpu_id]
            gpu.allocations.pop(task_id, None)
            actions.append(
                RecoveryAction(
                    kind="release",
                    task_id=task_id,
                    gpu_id=pl.gpu_id,
                    node=gpu.node,
                    detail="%s: returned %.3f fraction on %s"
                    % (reason, pl.fraction, pl.gpu_id),
                )
            )
        return actions

    # ------------------------------------------------------------------
    # cancel / migrate / failure
    # ------------------------------------------------------------------
    def cancel(self, task_id: str) -> List[RecoveryAction]:
        """Cancel a task: fractions are returned and queued tasks retried."""
        with self._lock:
            if task_id not in self.tasks:
                raise KeyError("unknown task %r" % task_id)
            actions = self._release(task_id, "cancel")
            del self.tasks[task_id]
            if task_id in self.queue:
                self.queue.remove(task_id)
            self.recovery_log.extend(actions)
            self._drain_queue()
            return actions

    def migrate(self, task_id: str, target_node: Optional[str] = None) -> bool:
        """Move a placed task off its current cards (optionally to a node).

        Returns True when the task lands on the requested target (or
        anywhere when no target is given).  If the target cannot take
        the task, the broker falls back to any card with capacity so
        the task keeps running, and returns False.  The task is only
        requeued when no capacity exists anywhere.
        """
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None or task_id not in self.placements:
                return False
            actions = self._release(task_id, "migrate")
            placed = self._try_place(task, target_node=target_node)
            if not placed and target_node is not None:
                if self._try_place(task):
                    actions.append(
                        RecoveryAction(
                            kind="migrate",
                            task_id=task_id,
                            detail="migrate: target full, fell back to "
                                   "original placement",
                        )
                    )
                    self.recovery_log.extend(actions)
                    self._drain_queue()
                    return False
            if not placed:
                self.queue.append(task_id)
                actions.append(
                    RecoveryAction(
                        kind="requeue",
                        task_id=task_id,
                        detail="migrate: no capacity, task requeued",
                    )
                )
            else:
                actions.append(
                    RecoveryAction(
                        kind="migrate",
                        task_id=task_id,
                        detail="migrate: task re-placed",
                    )
                )
            self.recovery_log.extend(actions)
            self._drain_queue()
            return placed

    def fail_node(self, node: str) -> List[RecoveryAction]:
        """Take a node offline; evicted tasks are migrated or requeued."""
        with self._lock:
            actions = [
                RecoveryAction(
                    kind="node-offline", task_id=None, node=node,
                    detail="node %s marked offline" % node,
                )
            ]
            for gpu in self.gpus.values():
                if gpu.node == node:
                    gpu.online = False
            victims = [
                tid
                for tid, pls in self.placements.items()
                if any(self.gpus[p.gpu_id].node == node for p in pls)
            ]
            for tid in victims:
                actions.extend(self._release(tid, "node-failure"))
                task = self.tasks[tid]
                if self._try_place(task):
                    actions.append(
                        RecoveryAction(
                            kind="migrate", task_id=tid,
                            detail="node-failure: task re-placed elsewhere",
                        )
                    )
                else:
                    self.queue.append(tid)
                    actions.append(
                        RecoveryAction(
                            kind="requeue", task_id=tid,
                            detail="node-failure: no capacity, task requeued",
                        )
                    )
            self.recovery_log.extend(actions)
            return actions

    # ------------------------------------------------------------------
    # defragmentation
    # ------------------------------------------------------------------
    def defragment(self) -> List[RecoveryAction]:
        """Consolidate small allocations to free whole cards."""
        with self._lock:
            actions = []
            small_tasks = [
                self.tasks[tid]
                for tid, pls in self.placements.items()
                if len(pls) == 1
                and pls[0].fraction < SMALL_TASK_THRESHOLD
                and tid in self.tasks
            ]
            if not small_tasks:
                return actions
            # Consolidation target: the card already hosting the most
            # small tasks (ties broken by highest usage).
            counts: Dict[str, int] = {}
            for task in small_tasks:
                gid = self.placements[task.task_id][0].gpu_id
                counts[gid] = counts.get(gid, 0) + 1
            target_gid = max(
                counts, key=lambda g: (counts[g], self.gpus[g].used)
            )
            target = self.gpus[target_gid]
            for task in small_tasks:
                src = self.gpus[self.placements[task.task_id][0].gpu_id]
                if src.gpu_id == target_gid:
                    continue
                if target.can_host(task.fraction, task.strict_mps):
                    self._release(task.task_id, "defrag")
                    self._assign(task, target, task.fraction)
                    actions.append(
                        RecoveryAction(
                            kind="defrag-move",
                            task_id=task.task_id,
                            gpu_id=target_gid,
                            detail="defrag: moved %s -> %s"
                            % (task.task_id, target_gid),
                        )
                    )
            self.recovery_log.extend(actions)
            self._drain_queue()
            return actions

    # ------------------------------------------------------------------
    # queue / reporting
    # ------------------------------------------------------------------
    def _drain_queue(self) -> None:
        """Retry queued tasks in FIFO order after capacity frees up."""
        still_waiting = []
        for tid in self.queue:
            task = self.tasks.get(tid)
            if task is not None and self._try_place(task):
                continue
            still_waiting.append(tid)
        self.queue = still_waiting

    def report(self) -> dict:
        """Snapshot: allocations, unused fractions, queue, recoveries."""
        with self._lock:
            return {
                "allocations": {
                    tid: [(p.gpu_id, round(p.fraction, 6)) for p in pls]
                    for tid, pls in sorted(self.placements.items())
                },
                "unused_fraction": {
                    gid: round(g.free, 6)
                    for gid, g in sorted(self.gpus.items())
                    if g.online
                },
                "mps_usage": {
                    gid: (g.mps_used, g.mps_effective_quota)
                    for gid, g in sorted(self.gpus.items())
                },
                "oversold_gpus": [
                    gid for gid, g in sorted(self.gpus.items()) if g.is_oversold()
                ],
                "queued": list(self.queue),
                "recovery_actions": [
                    (a.kind, a.task_id, a.detail) for a in self.recovery_log
                ],
            }
