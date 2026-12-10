from dataclasses import replace


def _patch_draft_model_config() -> None:
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    original = SpecDecodeBaseProposer._create_draft_vllm_config
    if getattr(original, "_mr_v4_draft_config_patch", False):
        return

    def _create_draft_vllm_config(self):
        config = original(self)
        draft_model_config = self.speculative_config.draft_model_config
        if draft_model_config is not None and config.model_config is not draft_model_config:
            config = replace(config, model_config=draft_model_config)
        return config

    _create_draft_vllm_config._mr_v4_draft_config_patch = True
    SpecDecodeBaseProposer._create_draft_vllm_config = _create_draft_vllm_config


_patch_draft_model_config()


# vLLM 0.20.1 dense models never publish DP load-balancing counts; see dense_dp_lb.
import dense_dp_lb  # noqa: E402

dense_dp_lb.install()
