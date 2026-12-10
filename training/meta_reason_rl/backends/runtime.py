"""Small policy runtime contract shared by all scaffold versions."""
from typing import Protocol, Any


class PolicyRuntime(Protocol):
    tokenizer: Any

    async def tokenize(self, content: str, kwargs: dict) -> list[int]: ...

    async def generate(self, *, request_id: str, prompt_ids: list[int],
                       sampling_params: dict) -> Any: ...


class GenerationVersion(tuple):
    """Legacy min/max pair plus optional engine-owned per-token provenance."""
    def __new__(cls, minimum=None, maximum=None, generation=None):
        obj = super().__new__(cls, (minimum, maximum))
        obj.generation = generation
        return obj

    def __reduce__(self):
        return type(self), (*self, self.generation)


async def gather_cancel_on_error(*coroutines):
    """Join related work, settling every child before propagating an error."""
    import asyncio
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
