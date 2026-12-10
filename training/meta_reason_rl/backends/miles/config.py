"""Load and validate LOrE RL configuration without Hydra or verl."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

MANAGER_DEFAULT = "training.meta_reason_rl.lore_rollout.MetaReasoningFlatManagerV5"
MANAGER_ROLE_ABLATION = "training.meta_reason_rl.role_ablation.MetaReasoningFlatManagerV5RoleAblation"


def scaffold_config(version: str = "lore", *, model: str, overrides=(), config_path=None):
    if version not in ("lore", "v4", "v5"):
        raise ValueError(f"unsupported scaffold {version!r}; expected 'lore'")
    cfg = OmegaConf.load(CONFIG_DIR / "lore_rl.yaml")
    cfg.actor_rollout_ref.model.path = model
    if cfg.reward.reward_kwargs.judge.correctness_prompt_path is None:
        cfg.reward.reward_kwargs.judge.correctness_prompt_path = str(PROMPTS_DIR / "correctness_judge.txt")
    if cfg.reward.reward_kwargs.binary_judge.prompt_path is None:
        cfg.reward.reward_kwargs.binary_judge.prompt_path = str(PROMPTS_DIR / "binary_answer_judge.txt")
    if cfg.meta_reasoning.direction_judge.judge.prompt_path is None:
        cfg.meta_reasoning.direction_judge.judge.prompt_path = str(PROMPTS_DIR / "direction_judge.txt")

    if config_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))

    mr = cfg.meta_reasoning
    if mr.train_on != "mr" or not mr.train_fa:
        raise ValueError("LOrE Miles RL trains orchestrator (MR) and final answer (FA) with frozen external E")
    if not mr.use_dummy and not (mr.e_model.endpoint_url or mr.e_model.endpoints):
        raise ValueError("configure a frozen external executor endpoint or fleet (E_MODEL_ENDPOINT_URL)")
    if not mr.use_dummy and not mr.e_model.model:
        raise ValueError("configure the frozen executor model identity (E_MODEL_NAME)")
    for endpoint in mr.e_model.endpoints or []:
        if endpoint.get("model", mr.e_model.model) != mr.e_model.model:
            raise ValueError("every frozen executor fleet endpoint must use the configured E model identity")
    cfg.trainer.save_freq = 0
    cfg.trainer.resume_mode = "disable"
    OmegaConf.resolve(cfg)
    return cfg


def make_manager(args, runtime, *, evaluation: bool = False):
    cfg = OmegaConf.create(args.mr_scaffold_config)
    if evaluation:
        cfg.meta_reasoning.buffer.enable = False
        cfg.meta_reasoning.buffer.warmstart_path = None
    frozen = list(cfg.meta_reasoning.get("frozen_roles") or [])
    path = MANAGER_ROLE_ABLATION if frozen else MANAGER_DEFAULT
    module, _, name = path.rpartition(".")
    return getattr(import_module(module), name)(cfg, runtime=runtime)
