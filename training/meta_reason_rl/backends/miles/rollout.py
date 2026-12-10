"""Miles' continuous async producer with the shared MR/E/FA group generator."""
import asyncio
import copy
import hashlib
import time
from pathlib import Path
from uuid import uuid4

from miles.rollout.base_types import GenerateFnOutput
from miles.rollout.fully_async_data_buffer import DataBufferInput
from miles.rollout.fully_async_rollout import FullyAsyncRolloutFn
from training.meta_reason_rl.backends.miles.evaluation import run_eval_datasets
from miles.rollout.base_types import RolloutFnEvalOutput, compute_kv_cache_namespace
from miles.utils.types import Sample

from training.meta_reason_rl.flat_rollout import _problem_from_raw_prompt
from training.meta_reason_rl.backends.miles.config import make_manager
from training.meta_reason_rl.backends.miles.runtime import MilesRuntime, PromptTooLong
from training.meta_reason_rl.backends.miles.samples import export_group


# Per-group metrics that only mean something when the direction/compaction judges ran.
# Count-based width metrics (over_bonus_cap, too_few_directions, ...) stay on every group.
JUDGE_DERIVED_METRICS = frozenset({
    'direction_judge/layers', 'direction_judge/directions', 'direction_judge/parse_retries',
    'direction_judge/new_frac', 'direction_judge/developing_frac', 'direction_judge/verification_frac',
    'direction_judge/progress_frac', 'direction_judge/all_progress_layer_frac',
    'direction_judge/progressing_directions_per_layer', 'direction_judge/bonus_earned_mean',
    'reward/direction_bonus_mean', 'reward/compaction_bonus_mean',
})


def full_group_selected(uid, frac):
    """Deterministic in the (random) group id, so selection is unbiased with respect to
    what the group later does and touches no training RNG."""
    if frac <= 0:
        return False
    return int(hashlib.sha256(str(uid).encode()).hexdigest()[:8], 16) / 2**32 < frac


def branch_inputs(manager, samples, *, evaluation):
    memo, branches = {}, []
    uid = uuid4().hex
    full_group = not evaluation and full_group_selected(uid, getattr(manager, '_dump_full_group_frac', 0.0))
    judge_frac = getattr(manager, '_shaping_judge_group_frac', 1.0)
    shaping_judge = evaluation or judge_frac >= 1.0 or full_group_selected(uid, judge_frac)
    for sample in samples:
        if sample.metadata is None:
            sample.metadata = {}
    # The samples' own metadata dicts (not copies): scaffolds may record per-group state
    # (v6 stores its sampled budget) that must survive Miles' retry of the same samples.
    infos = [sample.metadata for sample in samples]
    for i, sample in enumerate(samples):
        problem = sample.prompt if isinstance(sample.prompt, str) else _problem_from_raw_prompt(sample.prompt)
        if not problem.strip():
            raise ValueError('empty scaffold problem')
        if branches and problem != branches[0].problem:
            raise ValueError('a GRPO group must contain one problem')
        info = infos[i]
        extra = manager._branch_extra({'extra_info': infos}, i, problem, uid, evaluation, memo)
        branches.append(manager._new_branch(idx=i, problem=problem, rubric=str((sample.label.get('ground_truth', '')
                        if isinstance(sample.label, dict) else sample.label) or ''),
            reference=str(info.get('reference_answer') or ''), uid=uid,
            record=manager._dump_all_rollouts or full_group or (manager._dump_k > 0 and i == 0), **extra))
        branches[-1].full_group_dump = full_group
        branches[-1].shaping_judge = shaping_judge
    if hasattr(manager, 'active_progress_bonus'):
        # One bonus rule per group, fixed at creation: GRPO compares siblings, so a
        # group straddling progress_bonus_until_step must not mix paid and unpaid rows.
        bonus = manager.active_progress_bonus()
        for branch in branches:
            branch.progress_bonus = bonus
    return branches


async def run_group(manager, runtime, samples, *, evaluation=False, sampling_params=None,
                    sample_done_callback=None):
    branches = branch_inputs(manager, samples, evaluation=evaluation)
    async def run(branch, source):
        try:
            with runtime.request(source, evaluation=evaluation, sampling_params=sampling_params):
                return await manager._run_branch(branch, manager._val_judge if evaluation else manager._judge)
        except PromptTooLong:
            branch.dropped = branch.dropped_overlong = True
            branch.termination = 'prompt_overlong'
            return branch
    tasks = [asyncio.create_task(run(br, sample)) for br, sample in zip(branches, samples, strict=True)]
    if sample_done_callback:
        for task in tasks:
            task.add_done_callback(lambda _task: sample_done_callback())
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


_MR_METRIC_PREFIXES = ('reward', 'flat_rollout', 'direction_judge', 'e_fleet', 'meta_reasoning')
_mr_metrics_bound = False


def _bind_mr_metrics_to_rollout_step():
    """Plot the scaffold's metric families against Miles' optimizer-step counter.

    Miles binds only train/*, rollout/*, perf/* and eval/* to its step metrics; the MR
    families arrive in the same rollout log call but would otherwise plot against
    W&B's internal per-log-call step (several calls per optimizer step)."""
    global _mr_metrics_bound
    if _mr_metrics_bound:
        return
    try:
        import wandb
        if wandb.run is None:
            return
        for prefix in _MR_METRIC_PREFIXES:
            wandb.define_metric(f'{prefix}/*', step_metric='rollout/step')
        _mr_metrics_bound = True
    except Exception:  # noqa: BLE001 - metrics wiring must never affect training
        pass


class MetaReasoningRolloutFn(FullyAsyncRolloutFn):
    """All scheduling, queue capacity and staleness filtering stay in Miles."""
    def __init__(self, input):
        super().__init__(input)
        self.runtime = MilesRuntime(self.state)
        self.manager = make_manager(self.args, self.runtime)
        self._rollout_id = int(getattr(self.args, 'start_rollout_id', 0) or 0)
        if hasattr(self.manager, 'set_policy_step'):
            # Placeholder until the first get() sets the real step (start_rollout_id is
            # not known yet here); the producer only starts generating after that get().
            self.manager.set_policy_step(self._rollout_id)

    async def __call__(self, input):
        _bind_mr_metrics_to_rollout_step()
        if not input.evaluation:
            self._rollout_id = input.rollout_id
            if hasattr(self.manager, 'set_policy_step'):
                self.manager.set_policy_step(input.rollout_id)
        result = await super().__call__(input)
        if not input.evaluation:
            result.metrics = {**(result.metrics or {}), **self.manager.rollout_metrics()}
        return result

    async def _generate_group(self, prompt_group):
        started = time.monotonic()
        branches = await run_group(self.manager, self.runtime, prompt_group,
                                   sample_done_callback=self._scheduler.sample_done_callback)
        # Group lifetime = start to slowest sibling done; with the weight-publication
        # period it sets how stale the group is when the trainer consumes it.
        wall_s = time.monotonic() - started
        groups, prepared = export_group(self.manager, branches, prompt_group)
        metrics = self.manager._metrics(branches, prepared['live'], prepared['rows_per_branch'])
        metrics.update(self.manager._length_metrics(branches))
        metrics['flat_rollout/group_wall_s'] = wall_s
        if getattr(self.manager, '_shaping_judge_group_frac', 1.0) < 1.0:
            sampled = bool(branches and getattr(branches[0], 'shaping_judge', True))
            metrics['shaping_judge/sampled_group'] = float(sampled)
            if not sampled:
                # No judge ran: drop judge-derived means rather than log them as zeros.
                for key in [k for k in metrics if k in JUDGE_DERIVED_METRICS or k.startswith('compaction_judge/')]:
                    del metrics[key]
        if hasattr(self.manager, 'active_progress_bonus'):
            metrics['direction_judge/progress_bonus_active'] = self.manager.active_progress_bonus()
        print(f'[GROUP-DONE] unix={time.time():.0f} wall_s={wall_s:.0f} branches={len(branches)} '
              f'rows={sum(len(g) for g in groups)}', flush=True)
        self.manager._flat_stat_window.append(metrics)
        versions = [v[1] for v in prepared['row_version'] if v[1] is not None]
        version = max(versions, default=self._rollout_id)
        self.manager._writeback(branches, version)
        if self.manager._dump_all_rollouts:
            self.manager._dump(branches, version, append=True)
        elif self.manager._dump_k:
            if version != self.manager._dump_ver:
                self.manager._dump_ver, self.manager._dump_count = version, 0
            if self.manager._dump_count < self.manager._dump_k:
                self.manager._dump_count += 1
                self.manager._dump([branches[0]], version, append=True)
        if branches and getattr(branches[0], 'full_group_dump', False):
            adv = prepared['branch_adv']
            self.manager._dump(branches, version, append=True, tag='_groups', extra={
                br.idx: {'group_full': True, 'group_size': len(branches), 'dropped': bool(br.dropped),
                         'advantage': adv.get(br.idx),
                         'shaping_judged': bool(getattr(br, 'shaping_judge', True))} for br in branches})
        return DataBufferInput(prompt_group=prompt_group, group=groups)

    async def _call_eval(self, input):
        # Dedicated checkpoint-eval fleets receive their own policy runtime.
        # E and judge clients remain persistent on the owning manager.
        state = copy.copy(input.generate_state or self.state)
        runtime = MilesRuntime(state)
        state.generate_fn_semaphore = asyncio.Semaphore(self.args.mr_eval_concurrency)
        manager = make_manager(self.args, runtime, evaluation=True)
        if hasattr(manager, 'set_policy_step'):
            # The eval manager computes the same (unreported) direction shaping; without
            # a step, progress_bonus_until_step raises in every eval branch.
            manager.set_policy_step(self._rollout_id)
        async def evaluate(generate_input):
            [branch] = await run_group(manager, runtime, [generate_input.sample], evaluation=True,
                                       sampling_params=generate_input.sampling_params)
            sample = copy.deepcopy(generate_input.sample)
            # Evaluation reports one raw correctness score per full trajectory,
            # never one score per MR row and never the shaped training reward.
            sample.reward = branch.judge_reward
            sample.response = branch.terminal_answer or ''
            sample.status = Sample.Status.TRUNCATED if branch.termination in ('mr_truncated', 'fa_truncated') else Sample.Status.COMPLETED
            if branch.steps:
                prompt, response, logprobs = branch.steps[-1]
                sample.tokens, sample.response_length = list(prompt) + list(response), len(response)
                sample.rollout_log_probs = logprobs
            sample.metadata = {**sample.metadata, 'mr_termination': branch.termination}
            return GenerateFnOutput(samples=sample)
        state.generate_function = evaluate
        shared = input.generate_state is None
        if shared:
            self._producer_resumed.clear()
        try:
            return RolloutFnEvalOutput(data=await run_eval_datasets(
                state, self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input)))
        finally:
            if shared:
                self._producer_resumed.set()
            await close_clients(manager)

    def save(self, directory: Path):
        super().save(directory)
        if self.manager._buffer is not None:
            self.manager._buffer.save_jsonl(directory / 'trajectory_buffer.jsonl')

    def load(self, directory: Path):
        # Validate the scaffold state before admitting the restored ready queue.
        buffer = self.manager._buffer
        path = directory / 'trajectory_buffer.jsonl'
        if buffer is not None:
            if not path.exists():
                raise ValueError(f'missing scaffold checkpoint {path}')
            if hasattr(buffer, 'load_rng') and not getattr(self.manager, '_buffer_enabled', True):
                # A disabled buffer is never sampled: restore only its RNG (budget sampling
                # draws from it), so a run that changed its budget ranges can still resume.
                buffer.load_rng(path)
            elif hasattr(buffer, 'load_checkpoint'):
                buffer.load_checkpoint(path)
            else:
                from training.meta_reason_rl.buffer.buffer_checkpoint import load_buffer_snapshot
                load_buffer_snapshot(self.manager, str(path), uncovered='empty_prefix')
        super().load(directory)

    async def dispose(self):
        await super().dispose()
        tasks = [running.task for running in self._running_tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await close_clients(self.manager)


async def close_clients(manager):
    clients = {id(c): c for c in (manager._judge, manager._val_judge,
                                 manager._direction_judge, getattr(manager, '_compaction_judge', None),
                                 manager._ext_e) if c is not None}
    await asyncio.gather(*(client.aclose() for client in clients.values()), return_exceptions=True)
