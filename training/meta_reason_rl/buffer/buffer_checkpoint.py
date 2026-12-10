"""Trajectory-buffer checkpoint snapshot + resume — the SHARED core.

The prefix-conditioned trajectory buffer (``trajectory_buffer.TrajectoryBuffer``)
lives inside the v3 rollout manager and drifts on-policy during training (writeback).
To resume a buffer-enabled run correctly we must snapshot the LIVE buffer (incl. that
drift) into verl's per-step checkpoint dir on save, and restore it before rollout on
resume — never silently re-seed from the stale offline warm-start.

This module is the owner-agnostic core used by BOTH execution modes, so the save/load
semantics (atomic write, meta sidecar, key-algo + coverage integrity gates,
``require_on_resume`` / ``save_with_checkpoint`` honoring) are written exactly ONCE:

- **Colocate** (``trainer.py`` ``flat_fit``): the TRAINER owns the manager; its
  ``_save_buffer_checkpoint`` / ``_load_buffer_checkpoint`` wrappers call in here.
- **Fully-async / Mode 4** (``async_patches.py``): the ROLLOUTER (a Ray actor) owns the
  manager; the ``save_checkpoint`` / ``load_checkpoint`` hooks installed there call in
  here. The trainer hands the rollouter the per-step dir at the checkpoint boundary, so
  the same path scheme is reused (``{global_step_N}/trajectory_buffer.jsonl``).

Intentionally **import-light** (no torch / verl at module load): a ``manager`` here is
any object exposing the buffer attrs the v3 manager sets — ``_buffer`` (a
``TrajectoryBuffer``), ``_buffer_save_with_ckpt``, ``_buffer_require_on_resume``. The
heavier ``trajectory_buffer`` / ``flat_rollout`` imports are lazy, inside the functions.

See ``docs/trajectory_buffer.md`` / ``TRAJECTORY_BUFFER_PLAN.md`` §4i.
"""
from __future__ import annotations

import json
import os

# The buffer snapshot filename inside a ``global_step_{N}/`` checkpoint dir. The single
# source of truth for BOTH modes — colocate builds the path via ``buffer_jsonl_path``,
# async joins this onto the per-step dir verl hands the rollouter. Keep them coupled.
BUFFER_FILENAME = "trajectory_buffer.jsonl"


def buffer_jsonl_path(default_local_dir: str, global_step: int) -> str:
    """The buffer snapshot path inside verl's per-step checkpoint dir:
    ``{default_local_dir}/global_step_{N}/trajectory_buffer.jsonl`` — coupled to the
    weights it was generated against (same dir verl writes the actor into). The async
    rollouter is handed ``{default_local_dir}/global_step_{N}`` directly, so it joins
    ``BUFFER_FILENAME`` itself; this helper keeps the colocate path identical."""
    return os.path.join(default_local_dir, f"global_step_{global_step}", BUFFER_FILENAME)


def resolve_resume_buffer_path(config):
    """The buffer-snapshot path this run RESUMES from
    (``{global_step_N}/trajectory_buffer.jsonl``), or ``None`` for a fresh run.

    Mirrors verl's ``FullyAsyncRollouter.load_checkpoint`` dir resolution so the async
    manager (which owns its own buffer persistence — the rollouter's ``save_checkpoint``
    can't be monkeypatched under Ray) reloads from the SAME dir verl resumed the
    actor/dataloader from. ``find_latest_ckpt_path`` returns ``None`` until a checkpoint
    exists, so a fresh run resolves to ``None`` and the caller keeps the offline
    warm-start."""
    import os

    # Defensive access (config is OmegaConf in the real run; a minimal dict in tests). A
    # missing trainer / resume_mode ⇒ treat as a fresh run (no resume), never raise.
    trainer = config.get("trainer", {}) or {}
    resume_mode = trainer.get("resume_mode", "disable")
    if resume_mode == "disable":
        return None
    if trainer.get("default_hdfs_dir") is not None:
        return None  # hdfs resume isn't implemented locally; nothing to read a buffer from
    if resume_mode == "resume_path":
        folder = trainer.get("resume_from_path") or ""
        if not folder:
            return None
        if not os.path.isabs(folder):
            folder = os.path.join(os.getcwd(), folder)
    else:  # "auto": latest checkpoint directory under default_local_dir, or None on fresh run
        cf = trainer.get("default_local_dir") or ""
        if not cf:
            return None
        if not os.path.isabs(cf):
            cf = os.path.join(os.getcwd(), cf)
        tracker = os.path.join(cf, "latest_checkpointed_iteration.txt")
        folder = None
        if os.path.isfile(tracker):
            with open(tracker, encoding="utf-8") as fh:
                step = fh.read().strip()
            for cand in (os.path.join(cf, f"iter_{int(step):07d}") if step.isdigit() else "", os.path.join(cf, f"global_step_{step}")):
                if cand and os.path.isdir(cand):
                    folder = cand
                    break
    if not folder:
        return None
    return os.path.join(folder, BUFFER_FILENAME)


def train_problem_keys(config):
    """The set of ``problem_key`` over the materialized train parquet
    (``config.data.train_files``) — the keys the dataloader will sample, computed with
    the SAME reconstruction the rollout uses (``_problem_from_raw_prompt`` over the
    ``prompt`` column). Returns ``None`` (best-effort) if the file can't be read, so the
    coverage gate on resume degrades to a warning + the rollout-time ``sample_prefix``
    assert. Shared by the colocate trainer and the async rollouter (both carry the same
    ``config.data.train_files``)."""
    try:
        import pandas as pd

        from training.meta_reason_rl.flat_rollout import _problem_from_raw_prompt
        from training.meta_reason_rl.buffer.trajectory_buffer import problem_key

        train_files = config.data.get("train_files")
        if not train_files:
            return None
        paths = train_files if isinstance(train_files, (list, tuple)) else [train_files]
        keys: set = set()
        for p in paths:
            df = pd.read_parquet(p, columns=["prompt"])
            for raw_prompt in df["prompt"]:
                keys.add(problem_key(_problem_from_raw_prompt(list(raw_prompt))))
        return keys
    except Exception as exc:  # noqa: BLE001 — coverage check must never block resume
        print(f"[BUFFER-CKPT] could not read train keys for buffer coverage check "
              f"({exc}); skipping (rollout-time sample_prefix assert is the backstop).",
              flush=True)
        return None


def save_buffer_snapshot(manager, path: str, *, log_prefix: str = "[BUFFER-CKPT]") -> None:
    """Snapshot ``manager``'s live trajectory buffer into ``path``, atomically (the
    buffer's ``save_jsonl`` writes ``*.tmp`` then ``os.replace`` + a meta sidecar).

    Honors ``manager._buffer_save_with_ckpt`` (no-op when snapshotting is disabled) and
    is a no-op when the buffer is disabled (``_buffer`` is ``None``). Best-effort: a
    failure logs loudly but never raises into the checkpoint/training path.

    Caller MUST invoke this at a point where the buffer is quiescent:
    - colocate: after ``generate_sequences`` has fully returned (rollout done);
    - async: from the rollouter's ``save_checkpoint`` (an ``async def`` actor method on
      the SAME single event loop as generation). ``save_jsonl`` is synchronous and never
      awaits, so it cannot interleave with a concurrent group's ``_writeback`` — the
      snapshot is a consistent point-in-time capture INCLUDING the accumulated drift.
    """
    buf = getattr(manager, "_buffer", None)
    if buf is None:
        return
    if not getattr(manager, "_buffer_save_with_ckpt", True):
        return
    try:
        buf.save_jsonl(path)
        print(f"{log_prefix} saved trajectory buffer → {path} "
              f"({buf.num_problems()} problems, {len(buf)} trajectories)", flush=True)
    except Exception as exc:  # noqa: BLE001 — checkpoint diagnostics must never kill training
        print(f"{log_prefix} buffer checkpoint save failed: {exc}", flush=True)


def load_buffer_snapshot(manager, path: str, *, train_keys=None,
                         log_prefix: str = "[BUFFER-CKPT]", uncovered: str = "error") -> None:
    """Reload ``manager``'s trajectory buffer from ``path`` on resume, IN PLACE (the
    manager's live ``_buffer`` reference stays valid).

    Precedence (plan §4i): a checkpointed buffer wins — it is strictly fresher than the
    offline warm-start the manager already loaded in ``__init__`` (used ONLY at step 0).
    The CALLER decides when to call this (colocate: only when ``global_steps > 0``;
    async: only when a resume checkpoint folder was found) — this function assumes a
    resume is in progress and runs the full integrity gate:

      (1) require the buffer file — hard-error under ``require_on_resume`` (so a resumed
          buffer-enabled run with no saved buffer cannot silently re-seed from the stale
          offline warm-start). A missing snapshot is EXPECTED when
          ``save_with_checkpoint=false``, so that case downgrades to a warning instead;
      (2) require + validate the meta sidecar's ``key_algo`` (a normalization change
          between runs would silently shift keys);
      (3) recompute ``problem_key(traj.problem) == traj.key`` on a stored row (catches a
          drift the algo string alone would miss);
      (4) assert the resumed key set still covers the (pre-filtered) ``train_keys`` —
          else the dataloader would sample a problem the buffer can't serve. Skipped when
          ``train_keys is None`` (degrades to the rollout-time ``sample_prefix`` assert).

    No-op when the buffer is disabled (``_buffer`` is ``None``).
    """
    buf = getattr(manager, "_buffer", None)
    if buf is None:
        return
    require = bool(getattr(manager, "_buffer_require_on_resume", True))
    save_with_ckpt = bool(getattr(manager, "_buffer_save_with_ckpt", True))
    if not os.path.exists(path):
        msg = (f"trajectory buffer missing on resume at {path}. A resumed "
               "buffer-enabled run with no saved buffer would mistrain (silent re-seed "
               "from the stale offline warm-start).")
        # A missing snapshot is EXPECTED when snapshotting is disabled
        # (save_with_checkpoint=false), so require_on_resume must NOT hard-error then —
        # otherwise save_with_checkpoint=false + require_on_resume=true bricks every resume.
        if require and save_with_ckpt:
            raise FileNotFoundError(
                msg + " Set meta_reasoning.buffer.require_on_resume=false to downgrade "
                "to a warning + offline re-seed.")
        reason = ("save_with_checkpoint=false (no snapshot is written)"
                  if not save_with_ckpt else "require_on_resume=false")
        print(f"{log_prefix} WARNING: {msg} {reason} → keeping the "
              "offline warm-start buffer.", flush=True)
        return
    # Version-owned buffer schemas validate and restore their own atomic state.
    if hasattr(buf, "load_checkpoint"):
        buf.load_checkpoint(path)
        return
    from training.meta_reason_rl.buffer.trajectory_buffer import KEY_ALGO, TrajectoryBuffer, problem_key

    # (2) The meta sidecar is REQUIRED for a checkpoint snapshot (save_jsonl always
    # writes it). A missing sidecar means a truncated/foreign/hand-edited snapshot —
    # refuse it rather than load a buffer we can't validate.
    meta_path = f"{path}.meta.json"
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"trajectory buffer meta sidecar missing at {meta_path} (the snapshot at "
            f"{path} is incomplete or not written by save_jsonl). Refusing to resume on "
            "an unvalidatable buffer.")
    with open(meta_path) as f:
        meta = json.load(f)
    if meta.get("key_algo") != KEY_ALGO:
        raise ValueError(
            f"trajectory buffer key_algo mismatch on resume: snapshot="
            f"{meta.get('key_algo')!r} vs current={KEY_ALGO!r}. The problem_key "
            "normalization changed between runs — keys would silently shift. "
            "Rebuild the buffer or restore the matching code version.")

    # Load into a TEMP buffer first so we can validate before swapping the live one.
    tmp = TrajectoryBuffer(max_per_problem=buf.max_per_problem,
                           max_sampled_step=buf.max_sampled_step)
    tmp.replace_from_jsonl(path)
    # (3) Recompute the key on a stored row: catches a normalization drift the
    # sidecar's algo string alone would miss (e.g. same algo name, changed code).
    for slot in tmp._store.values():
        for traj in slot:
            recomputed = problem_key(traj.problem)
            if recomputed != traj.key:
                raise ValueError(
                    f"trajectory buffer key recomputation failed on resume: stored "
                    f"key {traj.key!r} != problem_key(problem) {recomputed!r}. The "
                    "problem_key normalization is inconsistent with this snapshot.")
            break  # one row per slot is enough; the algo is global
        break      # one slot is enough to detect a drift
    # (4) Coverage: the resumed key set must still cover the pre-filtered train set
    # (writeback never removes keys, so this only fails if the dataset/buffer changed
    # between runs). Best-effort — if the train keys can't be read, warn rather than
    # block (the rollout-time sample_prefix assert is the backstop).
    if train_keys is not None:
        missing = train_keys - tmp.problem_keys()
        if missing and uncovered == "empty_prefix":
            # Allowed by policy: a dataset revision added problems the buffer has never
            # seen. They generate from scratch (sample_prefix -> ([], 0)) and are written
            # back after their first clean completion. Say how many, loudly, so a
            # mismatched dataset is still visible at bring-up.
            print(f"{log_prefix} resumed trajectory buffer covers "
                  f"{len(train_keys) - len(missing)}/{len(train_keys)} train problems; "
                  f"{len(missing)} uncovered problems will start with an EMPTY prefix "
                  f"(meta_reasoning.buffer.uncovered=empty_prefix).", flush=True)
        elif missing:
            raise ValueError(
                f"resumed trajectory buffer does not cover {len(missing)} of "
                f"{len(train_keys)} train problems (e.g. {sorted(missing)[:3]}). The "
                "dataset or buffer changed between runs; rebuild the buffer to cover "
                "the current train set, or set meta_reasoning.buffer.uncovered="
                "empty_prefix to start the new problems from scratch.")

    buf.replace_from_jsonl(path)
    print(f"{log_prefix} resumed trajectory buffer ← {path} "
          f"({buf.num_problems()} problems, {len(buf)} trajectories)", flush=True)


__all__ = [
    "BUFFER_FILENAME",
    "buffer_jsonl_path",
    "train_problem_keys",
    "save_buffer_snapshot",
    "load_buffer_snapshot",
]
