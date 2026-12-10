# LOrE: Training Language Models to Orchestrate Their Own Exploration

This codebase accompanies our paper: [Training Language Models to Orchestrate Their Own Exploration](https://arxiv.org/abs/2612.13552) (2026).

<p align="center">
  <img src="assets/paper_headline.png" alt="Training Language Models to Orchestrate Their Own Exploration">
</p>

**Project Website:** [https://cmu-aire.github.io/LOrE/](https://cmu-aire.github.io/LOrE/) — contains an interactive paper, including interactive plots and examples of exploration orchestration from our models.

**LOrE** (*Learning to Orchestrate Exploration*) is a two-stage training and inference framework for coordinating multi-agent exploration across long reasoning horizons. The motivation for this is to combat *exploration contraction*, which is the tendency for CoT reasoning to stop exploring new ideas and directions as reasoning progresses. In LOrE, we train an **orchestrator** LLM to iteratively propose exploration directions; parallel **executor** LLMs are then used to investigate each direction independently and return compact summaries of their findings. Once exploration finishes, the orchestrator synthesizes a standalone final answer from the accumulated findings.

## Repository Structure

- [`synthetic/`](synthetic/): Synthetic midtraining data pipeline (direction proposal/screening, parallel execution, and deferred orchestration CoT synthesis). Requires only vLLM + API clients.
- [`training/`](training/): Midtraining SFT, LOrE multi-turn RL (with context buffer and exploration bonus), frozen executor serving, and standard single-turn RL baselines via a pinned [`miles`](training/miles) submodule.
- [`inference/`](inference/): LOrE inference harness (single-model, dual-model, Qwen3.5 MTP speculative decoding, forced-FA depth scaling), Reasoning Cache (`rc`), Recursive Self-Aggregation (`rsa`), single-shot CoT baselines, and evaluation judges/prompts for all 5 paper benchmarks. Requires only vLLM + API clients.
- [`analysis/`](analysis/): Section 3 and 6 analyses — direction-level octile exploration (`directions/`), idea-level leaving and replacement of bad ideas (`ideas/`, Section 6), token-level entropy and block-omission contraction (`entropy/`), and orchestration behavior audits (`behavior/`).

## Environments

We separate the lightweight **vLLM / API environment** (for synthetic data generation, inference, evaluation, and analysis) from the **training environment** (Miles / Megatron / SGLang):

### 1. Inference, Synthetic Data, Evaluation, and Analysis (vLLM only)

```bash
git clone --recurse-submodules https://github.com/IanYHWu/LOrE
cd LOrE
pip install -r requirements.txt
```

### 2. Training (Miles + Megatron + SGLang)

Training uses a frozen snapshot of [`IanYHWu/miles`](https://github.com/IanYHWu/miles) pinned at commit `80a407b98a` in [`training/miles`](training/miles). See [`training/README.md`](training/README.md) for the full training environment setup, SFT, LOrE RL, executor serving, and standard RL commands.

## Artifacts (Hugging Face)

| Artifact | Hugging Face Link |
|---|---|
| `LOrE-MidT-9B` | [HerrHruby/LOrE-MidT-9B](https://huggingface.co/HerrHruby/LOrE-MidT-9B) |
| `LOrE-RL-9B` | [HerrHruby/LOrE-RL-9B](https://huggingface.co/HerrHruby/LOrE-RL-9B) |
| `LOrE-MidT-27B` | [HerrHruby/LOrE-MidT-27B](https://huggingface.co/HerrHruby/LOrE-MidT-27B) |
| `LOrE-RL-27B` | [HerrHruby/LOrE-RL-27B](https://huggingface.co/HerrHruby/LOrE-RL-27B) |
| Midtraining Dataset (`LOrE-MidT-Data`) | [HerrHruby/LOrE-MidT-Data](https://huggingface.co/datasets/HerrHruby/LOrE-MidT-Data) |
| RL Training Dataset (`LOrE-RL-Data`) | [HerrHruby/LOrE-RL-Data](https://huggingface.co/datasets/HerrHruby/LOrE-RL-Data) |
| RL Context Buffer (`LOrE-RL-Buffer`) | [HerrHruby/LOrE-RL-Buffer](https://huggingface.co/datasets/HerrHruby/LOrE-RL-Buffer) |
| `TCSBench` Evaluation Benchmark | [HerrHruby/TCSBench-2026](https://huggingface.co/datasets/HerrHruby/TCSBench-2026) |

## Quickstart

- **Generate synthetic midtraining trajectories:** see [`synthetic/README.md`](synthetic/README.md)
- **Run SFT midtraining, LOrE multi-turn RL, or standard RL:** see [`training/README.md`](training/README.md)
- **Run LOrE / RC / RSA / CoT inference and evaluate on TCSBench, ArxivMath, IMO-ProofBench, FrontierScience Olympiad, and HLE-Diamond:** see [`inference/README.md`](inference/README.md)
- **Reproduce Section 3 direction, entropy, and orchestration behavior analyses, and the Section 6 idea analysis:** see [`analysis/README.md`](analysis/README.md)

## Citation

```bibtex
@misc{wu2026traininglanguagemodelsorchestrate,
      title={Training Language Models to Orchestrate Their Own Exploration},
      author={Ian Wu and Yuxiao Qu and Amrith Setlur and Shilun Li and Xuandi Ren and Satyaki Chakraborty and Venkatesan Guruswami and Aviral Kumar},
      year={2026},
      eprint={2612.13552},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.13552},
}
```
