"""Policy-only SGLang transport using Miles' native token/logprob handling.

The frozen executor continues to use meta_reason_rl.e_model, unchanged.
"""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_request_payload, compute_routing_headers, update_sample_from_response,
)
from miles.utils.http_utils import post
from miles.utils.types import Sample


class PolicyGenerationError(RuntimeError):
    pass


class PromptTooLong(PolicyGenerationError):
    pass


class MilesRuntime:
    def __init__(self, state):
        self.state = state
        self.tokenizer = state.tokenizer
        self._policy_semaphore = state.generate_fn_semaphore
        self._request = ContextVar('mr_policy_request')

    @contextmanager
    def request(self, sample, *, evaluation=False, sampling_params=None):
        token = self._request.set((sample, evaluation, sampling_params))
        try:
            yield
        finally:
            self._request.reset(token)

    async def tokenize(self, content, kwargs):
        ids = await asyncio.to_thread(
            self.tokenizer.apply_chat_template,
            [{'role': 'user', 'content': content}],
            tools=None, add_generation_prompt=True, tokenize=True, **kwargs)
        if hasattr(ids, 'get'):
            ids = ids['input_ids']
        if hasattr(ids, 'tolist'):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            if len(ids) != 1:
                raise ValueError('expected one policy prompt')
            ids = ids[0]
        return list(ids)

    async def generate(self, *, request_id, prompt_ids, sampling_params):
        source, evaluation, overrides = self._request.get()
        args = self.state.args
        limit = args.mr_scaffold_config['meta_reasoning']['train_prompt_len']
        if len(prompt_ids) > limit:
            raise PromptTooLong(f'policy prompt has {len(prompt_ids)} tokens, limit {limit}')
        params = {**self.state.sampling_params, **(overrides or {}),
                  **{k: v for k, v in sampling_params.items() if k not in ('logprobs', 'max_tokens')},
                  'max_new_tokens': sampling_params['max_tokens']}
        # Evaluation sampling is per request; never mutate the shared manager.
        if overrides:
            for key in ('temperature', 'top_p', 'top_k', 'sampling_seed'):
                if key in overrides:
                    params[key] = overrides[key]
        if params.get('top_k', -1) == 0:
            params['top_k'] = -1
        sample = Sample(index=source.index, group_index=source.group_index,
                        routing_key=source.routing_key or request_id,
                        kv_cache_namespace=source.kv_cache_namespace,
                        trainer_model_id=source.trainer_model_id)
        payload, halt = compute_request_payload(
            args, input_ids=prompt_ids, sampling_params=params, evaluation=evaluation,
            kv_cache_namespace=sample.kv_cache_namespace)
        if payload is None:
            raise PolicyGenerationError(f'policy prompt exhausts model context: {len(prompt_ids)} tokens ({halt})')
        url = f'http://{args.sglang_router_ip}:{args.sglang_router_port}/generate'
        async with self._policy_semaphore:
            output = await post(url, payload, headers=compute_routing_headers(args, sample))
        await update_sample_from_response(args, sample, payload=payload, output=output)
        if sample.status == Sample.Status.ABORTED:
            raise PolicyGenerationError('policy generation aborted; use Miles in_place or retract weight updates')
        response = sample.tokens[len(prompt_ids):]
        if not response or len(sample.rollout_log_probs or []) != len(response):
            raise PolicyGenerationError('policy response must contain exact output token IDs and logprobs')
        if not evaluation and not (args.debug_rollout_only or args.debug_skip_weight_update):
            if not sample.weight_versions or not all(call.spans for call in sample.weight_versions):
                raise PolicyGenerationError('training response lacks weight-version spans; staleness cannot be checked')
        sample.validate()
        versions = [int(span.version) for span in sample.all_weight_version_spans if str(span.version).isdigit()]
        return SimpleNamespace(token_ids=response, log_probs=sample.rollout_log_probs,
            extra_fields={'min_global_steps': min(versions, default=None),
                          'max_global_steps': max(versions, default=None), 'generation': sample})
