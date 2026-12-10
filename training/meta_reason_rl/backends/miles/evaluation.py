"""Scaffold evaluation with native Miles data/sampling and structured cancellation."""
import asyncio
import copy
from uuid import uuid4

from miles.rollout.base_types import GenerateFnInput, stamp_kv_cache_namespace
from miles.rollout.generate_utils.generate_endpoint_utils import policy_uses_routing_key
from miles.rollout.inference_rollout.inference_rollout_common import compute_sampling_params
from miles.utils.data import Dataset
from miles.utils.processing_utils import load_processor, load_tokenizer
from miles.utils.types import Sample
from training.meta_reason_rl.backends.runtime import gather_cancel_on_error


async def run_eval_datasets(state, cache, *, kv_cache_namespace=None):
    args = state.args
    async def dataset_rollout(cfg):
        if cfg.custom_generate_function_path:
            raise ValueError('evaluation must use the selected MR scaffold')
        key = cfg.cache_key + (args.hf_checkpoint, args.apply_chat_template, args.chat_template_path)
        if key not in cache:
            cache[key] = Dataset(cfg.path,
                tokenizer=load_tokenizer(args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True),
                processor=load_processor(args.hf_checkpoint, trust_remote_code=True), max_length=None,
                prompt_key=cfg.input_key, label_key=cfg.label_key, metadata_key=cfg.metadata_key,
                apply_chat_template=False)
        params = compute_sampling_params(args, temperature=cfg.temperature, top_p=cfg.top_p,
                                         top_k=cfg.top_k, max_new_tokens=cfg.max_response_len)
        async def evaluate(prompt, index, sibling):
            sample = copy.deepcopy(prompt)
            sample.index = index
            sample.metadata = cfg.inject_metadata(sample.metadata)
            stamp_kv_cache_namespace(sample, namespace=kv_cache_namespace)
            if policy_uses_routing_key(args):
                sample.routing_key = uuid4().hex
            sampling = dict(params)
            if getattr(args, 'sglang_enable_deterministic_inference', False):
                sampling['sampling_seed'] = args.rollout_seed + sibling
            async with state.generate_fn_semaphore:
                result = await state.generate_function(GenerateFnInput(
                    state=state, sample=sample, sampling_params=sampling, evaluation=True))
            return result.samples
        samples = await gather_cancel_on_error(*(
            evaluate(prompt, i * cfg.n_samples_per_eval_prompt + j, j)
            for i, prompt in enumerate(cache[key].samples)
            for j in range(cfg.n_samples_per_eval_prompt)))
        return cfg.name, {'rewards': [s.reward for s in samples],
                          'truncated': [s.status == Sample.Status.TRUNCATED for s in samples],
                          'samples': samples}
    return dict(await gather_cancel_on_error(*(dataset_rollout(cfg) for cfg in args.eval_datasets)))
