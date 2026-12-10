"""Prefix-conditioned trajectory buffer for v3 RL — storage, persistence, tooling.

This package is the single home for the trajectory-buffer machinery (see
``docs/trajectory_buffer.md`` / ``TRAJECTORY_BUFFER_PLAN.md``). It is consumed by the
v3 rollout manager (``flat_rollout_v3``), the colocate trainer, the async rollouter,
the dataset pre-filter (``main``), and the offline warm-start builder.

Layout:

- ``trajectory_buffer`` — the storage + sampling + persistence CORE
  (``problem_key`` / ``BufferedTrajectory`` / ``TrajectoryBuffer``). Import-light
  (no torch / verl), so it loads without the training stack.
- ``buffer_checkpoint`` — the SHARED snapshot/resume core used by BOTH the colocate
  trainer and the async rollouter (atomic write, meta sidecar, integrity gates).
  Import-light at module load (verl is imported lazily inside its functions).
- ``trainer_hooks`` — the colocate-trainer wrappers (``save_buffer_checkpoint`` /
  ``load_buffer_checkpoint``) the trainer's ``flat_fit`` calls at the checkpoint /
  resume boundaries. Keeps buffer-specific logic OUT of ``trainer.py``.
- ``build_trajectory_buffer`` — the offline warm-start builder CLI
  (``python -m meta_reason_rl.buffer.build_trajectory_buffer``). Pulls in
  ``inference.lore``, so it is NOT re-exported here (import it explicitly).

The data-core public API is re-exported so callers can write
``from training.meta_reason_rl.buffer import TrajectoryBuffer, problem_key``. The re-exports here
stay import-light (only ``trajectory_buffer``); import ``buffer_checkpoint`` /
``trainer_hooks`` from their submodules where needed.
"""
from training.meta_reason_rl.buffer.trajectory_buffer import (
    KEY_ALGO,
    BufferedTrajectory,
    Exploration,
    TrajectoryBuffer,
    problem_key,
)

__all__ = [
    "KEY_ALGO",
    "problem_key",
    "BufferedTrajectory",
    "TrajectoryBuffer",
    "Exploration",
]
