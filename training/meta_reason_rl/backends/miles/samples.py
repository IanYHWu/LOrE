"""Map shared branch credit to Miles rows without re-normalizing per turn."""
import copy

from miles.utils.types import Sample, SampleLineage


def export_group(manager, branches, source_samples, *, evaluation=False):
    prepared = manager._prepare_rows(branches)
    groups = [[] for _ in branches]
    # Build the per-branch fallbacks only when the manager gave no per-row values: a
    # dict.get default is evaluated eagerly, and rows of branches outside the MR/FA
    # baseline (v6 failed policy compactions) have no branch_adv/reward_of entry.
    row_adv = (prepared['row_adv'] if 'row_adv' in prepared
               else [prepared['branch_adv'][i] for i in prepared['row_branch']])
    row_rewards = (prepared['row_reward'] if 'row_reward' in prepared
                   else [prepared['reward_of'][i] for i in prepared['row_branch']])
    for row, bid, step, role, version, advantage, reward in zip(
        prepared['row_specs'], prepared['row_branch'], prepared['row_step'],
        prepared['row_role'], prepared['row_version'], row_adv, row_rewards, strict=True
    ):
        prompt, response, logprobs = row
        source, branch = source_samples[bid], branches[bid]
        generation = getattr(version, 'generation', None)
        sample = copy.deepcopy(generation) if generation is not None else Sample()
        if not response or (not manager._use_dummy and len(logprobs or []) != len(response)):
            raise ValueError('every trained MR/FA token needs its rollout logprob')
        sample.tokens = list(prompt) + list(response)
        sample.response_length = len(response)
        sample.response = manager.tokenizer.decode(response, skip_special_tokens=False)
        sample.prompt = manager.tokenizer.decode(prompt, skip_special_tokens=False)
        sample.rollout_log_probs = list(logprobs) if logprobs is not None else [0.0] * len(response)
        sample.loss_mask = [1] * len(response)
        sample.status = Sample.Status.COMPLETED if sample.status == Sample.Status.PENDING else sample.status
        sample.index, sample.group_index = source.index, source.group_index
        sample.rollout_id = source.index
        sample.label = source.label
        sample.reward = branch.judge_reward if evaluation else reward
        sample.metadata = {**source.metadata, 'mr_advantage': advantage,
                           'mr_role': role, 'mr_step': step, 'mr_termination': branch.termination,
                           'mr_judge_reward': branch.judge_reward, 'mr_dropped': False}
        sample.train_metadata = {'role': role, 'branch_index': bid, 'step': step}
        sample.validate()
        groups[bid].append(sample)

    # A masked carrier preserves the original n siblings and rollout identities.
    # Dropped branches were excluded from the shared advantage calculation. They
    # contribute no loss, and never force deletion of their valid siblings.
    for bid, (branch, source) in enumerate(zip(branches, source_samples, strict=True)):
        if not groups[bid]:
            generation = getattr(branch.step_versions[-1], 'generation', None) if branch.step_versions else None
            sample = copy.deepcopy(generation) if generation is not None else Sample()
            if not sample.response_length:
                eos = manager.tokenizer.eos_token_id
                if eos is None:
                    raise ValueError('masked dropped-branch carrier requires an EOS token')
                sample.tokens, sample.response_length = [eos, eos], 1
                sample.rollout_log_probs = [0.0]
            sample.index, sample.group_index = source.index, source.group_index
            sample.rollout_id, sample.label, sample.reward = source.index, source.label, 0.0
            sample.status = Sample.Status.COMPLETED
            sample.loss_mask = [0] * sample.response_length
            sample.remove_sample = True
            sample.metadata = {**source.metadata, 'mr_advantage': 0.0, 'mr_dropped': True,
                               'mr_judge_reward': branch.judge_reward, 'mr_termination': branch.termination}
            groups[bid] = [sample]
        for i, sample in enumerate(groups[bid]):
            sample.lineage = SampleLineage(source_sample_index=source.index,
                                           output_index=i, output_count=len(groups[bid]))
    if any(s.rollout_sampling_mask is not None for group in groups for s in group):
        from miles.utils.sampling_mask import RolloutSamplingMask
        for group in groups:
            for sample in group:
                if sample.remove_sample and sample.rollout_sampling_mask is None:
                    # A branch dropped before generation has no behavior policy.
                    # Give its fully masked carrier singleton supports so native
                    # CSR packing stays rectangular; these tokens have zero loss.
                    sample.rollout_sampling_mask = RolloutSamplingMask.from_mask_list(
                        [[token] for token in sample.tokens[-sample.response_length:]])
    return groups, prepared


def precomputed_rewards(args, samples):
    """Miles GRPO broadcasts these scalars; normalization already happened per branch."""
    return ([sample.reward for sample in samples],
            [sample.metadata['mr_advantage'] for sample in samples])


def keep_trainable_group(args, group, **kwargs):
    from miles.rollout.filter_hub.base_types import FilterOutput, iter_samples
    keep = any(not s.metadata.get('mr_dropped', False) for s in iter_samples(group))
    return FilterOutput(keep=keep, reason=None if keep else 'mr_all_branches_dropped')
