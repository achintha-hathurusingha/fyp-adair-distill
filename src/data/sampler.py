"""Per-batch task balancing for the 3-degradation training mix.

**The deviation from AdaIR, stated precisely.** AdaIR does no per-batch
balancing: ``sample_ids`` is a flat concatenation of per-task streams with
hand-tuned repeat multipliers (derain x120, denoise x3 per sigma, dehaze x1;
``dataset_utils.py:155-168``), shuffled once. A task's share of any given batch
is therefore whatever the shuffle produced — a batch can legitimately be all
dehaze. We instead hold the mix fixed *within* every batch. Both are defensible;
ours makes the gradient each optimizer step sees an all-in-one gradient rather
than a task-specialist one, and it makes "what was this model trained on" an
assertion rather than an expectation over a long run.

That distinction is not academic here. B0-denoise trained on one task for its
entire life and nothing noticed (finding F11). A sampler whose batch composition
can be asserted turns that class of failure into a test.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler


class BalancedTaskBatchSampler(Sampler[list[int]]):
    """Yields index batches holding an equal share of every task.

    Works purely from the dataset's task -> index-range map, so it never has to
    ask the dataset what a given index will turn out to be.

    **Uneven batch sizes.** If ``batch_size`` is not divisible by the number of
    tasks, the leftover slots cannot be shared within a single batch. They are
    handed out on a rotation across batches instead, so every task receives the
    same number of extras over an epoch — batch 0 gives its extra to denoise,
    batch 1 to derain, and so on. Rounding a quota up or down for a fixed task
    would give that task a permanent few-percent advantage.

    **Coverage, not i.i.d. draws.** Within a task the sampler walks a shuffled
    permutation of that task's range and reshuffles only once exhausted, so
    every index is used equally often. Independent draws would leave some images
    unseen and others repeated several times in the same epoch.

    Deterministic given ``(base_seed, epoch)``: the same seed yields the same
    batches, on any machine, at any worker count.
    """

    def __init__(self, task_ranges: dict[str, range], batch_size: int, *,
                 num_batches: int, base_seed: int = 0,
                 task_weights: dict[str, float] | None = None) -> None:
        """Args:
            task_ranges: task name -> the contiguous index range it owns, as
                returned by ``MultiTaskTrainDataset.task_ranges()``.
            batch_size: samples per batch (the MICRO-batch under accumulation).
            num_batches: batches to yield per epoch. The trainer is
                iteration-driven, so this is a budget rather than a dataset pass.
            base_seed: run seed. Folded together with the epoch and the task.
        """
        if not task_ranges:
            raise ValueError("task_ranges is empty; nothing to sample")
        n_tasks = len(task_ranges)
        if batch_size < n_tasks:
            raise ValueError(
                f"batch_size={batch_size} cannot hold all {n_tasks} tasks; "
                "a balanced batch needs at least one slot per task")
        if num_batches < 1:
            raise ValueError(f"num_batches must be >= 1, got {num_batches}")
        for task, rng in task_ranges.items():
            if len(rng) == 0:
                raise ValueError(f"task {task!r} owns no indices")

        self.tasks = list(task_ranges)
        self.ranges = task_ranges
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.base_seed = base_seed
        self.epoch = 0
        # First batch index __iter__ yields. 0 = the full stream. A resume sets it
        # to the number of micro-batches already consumed (set_start_batch), so a
        # resumed run sees exactly the batches a continuous run would have seen.
        self.start_batch = 0
        # Per-task share of each batch. None => equal split, the original
        # behaviour, reproduced exactly (see scripts/verify_sampler.py).
        if task_weights is None:
            self.task_weights = None
        else:
            missing = set(self.tasks) - set(task_weights)
            if missing:
                raise ValueError(f"task_weights missing tasks: {sorted(missing)}")
            tot = float(sum(task_weights[t] for t in self.tasks))
            if tot <= 0:
                raise ValueError("task_weights must sum to a positive value")
            self.task_weights = {t: task_weights[t] / tot for t in self.tasks}
            # every task must retain at least one slot, or the arm silently
            # becomes a different experiment than its name says
            quota = self.quotas(0)
            empty = [t for t, q in quota.items() if q == 0]
            if empty:
                raise ValueError(
                    f"task_weights give zero slots to {empty} at "
                    f"batch_size={batch_size}; raise the weight or the batch")

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for a new pass. Explicit, never auto-incremented — an
        implicit bump would make a resumed run diverge from a fresh one."""
        self.epoch = epoch

    def set_start_batch(self, batch_index: int) -> None:
        """Resume mid-stream: the next ``__iter__`` starts at ``batch_index``.

        Without this a resumed run restarted at batch 0 and re-trained on the
        data it had already seen (reports/pipeline_review/PIPELINE_REVIEW.md,
        finding 1: S48 repeated ~57 % of its micro-batches over three resumes).
        """
        if not 0 <= batch_index <= self.num_batches:
            raise ValueError(f"start batch {batch_index} outside [0, {self.num_batches}]")
        self.start_batch = int(batch_index)

    def quotas(self, batch_index: int) -> dict[str, int]:
        """Per-task slot counts for one batch. Public so tests can assert it."""
        n = len(self.tasks)
        if getattr(self, "task_weights", None) is None:
            base, extra = divmod(self.batch_size, n)
            counts = {t: base for t in self.tasks}
            for k in range(extra):              # rotate the leftovers
                counts[self.tasks[(batch_index * extra + k) % n]] += 1
            return counts
        # Weighted: floor each share, then rotate the remainder exactly as the
        # equal case does, so no task gets a permanent fractional advantage.
        counts = {t: int(self.batch_size * self.task_weights[t]) for t in self.tasks}
        extra = self.batch_size - sum(counts.values())
        for k in range(extra):
            counts[self.tasks[(batch_index * extra + k) % n]] += 1
        return counts

    def _permutation(self, task: str, cycle: int) -> np.ndarray:
        # Seeded on the task's POSITION, not hash(task): str hashing is salted
        # per process, so a name-derived seed would silently give a different
        # batch order on every launch.
        rng = np.random.default_rng(
            (self.base_seed, self.epoch, self.tasks.index(task), cycle))
        return rng.permutation(np.arange(self.ranges[task].start,
                                         self.ranges[task].stop))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        # Fast-forward over the first start_batch batches without building them:
        # after n draws from a task of length L the walk is in cycle n // L at
        # position n % L (a full cycle reshuffles lazily on the next draw, which
        # lands on the same permutation), so the state is pure arithmetic.
        # One-shot: a later pass over the loader (if the trainer ever exhausts it)
        # starts from batch 0 exactly as before this offset existed.
        start, self.start_batch = self.start_batch, 0
        consumed = dict.fromkeys(self.tasks, 0)
        for b in range(start):
            for task, quota in self.quotas(b).items():
                consumed[task] += quota
        cycle = {t: consumed[t] // len(self.ranges[t]) for t in self.tasks}
        pos = {t: consumed[t] % len(self.ranges[t]) for t in self.tasks}
        perms = {t: self._permutation(t, cycle[t]) for t in self.tasks}

        for b in range(start, self.num_batches):
            batch: list[int] = []
            for task, quota in self.quotas(b).items():
                for _ in range(quota):
                    if pos[task] >= len(perms[task]):
                        cycle[task] += 1
                        perms[task] = self._permutation(task, cycle[task])
                        pos[task] = 0
                    batch.append(int(perms[task][pos[task]]))
                    pos[task] += 1
            # Not shuffled within the batch: nothing in NAFNet mixes samples
            # across the batch dimension (no BatchNorm; LayerNorm2d and SCA are
            # both per-sample), so within-batch order is unobservable. Leaving
            # it grouped by task keeps a printed batch readable.
            yield batch
