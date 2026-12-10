"""Make vLLM's internal data-parallel load balancing work for DENSE models.

vLLM 0.20.1 starts a DP coordinator for dense models precisely to collect
per-engine (running, waiting) counts for the front-end load balancer, but only
the MoE engine class (DPEngineCoreProc) ever publishes them. Dense engines are
plain EngineCoreProc and stay silent, so the coordinator keeps broadcasting
zeros every 5 s; the front end then sends the first request of each window to
engine 0, the second to engine 1, ... and never sees requests already running.
With a few requests per window, engines 0-2 saturate while the rest idle.

This module publishes the counts from dense engines after every engine step,
exactly as DPEngineCoreProc._maybe_publish_request_counts does. install() is
called from this directory's sitecustomize (serve_executor.sh puts it on
PYTHONPATH); it patches vllm.v1.engine.core now if already imported, else when
it is first imported.
"""
import importlib.abc
import importlib.util
import sys

_TARGET = "vllm.v1.engine.core"


def _patch(core):
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.metrics.stats import SchedulerStats

    proc, dp_proc = core.EngineCoreProc, core.DPEngineCoreProc
    original = proc._process_engine_step

    def _process_engine_step(self):
        result = original(self)
        # DPEngineCoreProc (MoE) already publishes from its own busy loop.
        if getattr(self, "publish_dp_lb_stats", False) and not isinstance(self, dp_proc):
            counts = self.scheduler.get_request_counts()
            if counts != getattr(self, "_dense_lb_last_counts", None):
                self._dense_lb_last_counts = counts
                # Dense engines step independently, so there is no shared step
                # counter or wave; a constant (0, 0) skips the coordinator's
                # cross-engine step-ordering check without warnings.
                stats = SchedulerStats(*counts, step_counter=0, current_wave=0)
                self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))
        return result

    proc._process_engine_step = _process_engine_step
    proc._dense_dp_lb_patched = True
    print("[dense-dp-lb] patched EngineCoreProc to publish DP load-balancing counts",
          file=sys.stderr, flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader)
        return spec


def install() -> None:
    module = sys.modules.get(_TARGET)
    if module is not None:
        if not getattr(module.EngineCoreProc, "_dense_dp_lb_patched", False):
            _patch(module)
        return
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
