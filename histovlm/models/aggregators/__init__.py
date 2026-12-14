from histovlm.models.aggregators.base import AggregatorOutput, BaseAggregator

_MAMBA_AGGREGATORS = {"pathmamba", "pathmamba_mem"}

_REGISTRY: dict[str, type[BaseAggregator]] = {}

try:
    from histovlm.models.aggregators.pathmamba import PathMambaAggregator
    from histovlm.models.aggregators.pathmamba_mem import PathMambaMemAggregator

    _REGISTRY["pathmamba"] = PathMambaAggregator
    _REGISTRY["pathmamba_mem"] = PathMambaMemAggregator
except ImportError:
    PathMambaAggregator = None  # type: ignore[assignment,misc]
    PathMambaMemAggregator = None  # type: ignore[assignment,misc]


def build_aggregator(config: dict) -> BaseAggregator:
    agg_type = config.get("type", "pathmamba")
    if agg_type not in _REGISTRY:
        if agg_type in _MAMBA_AGGREGATORS:
            raise ImportError(
                f"Aggregator '{agg_type}' requires mamba_ssm. "
                "Install it with: uv sync"
            )
        raise ValueError(
            f"Unknown aggregator '{agg_type}'. Choose from: {list(_REGISTRY)}"
        )
    cfg = {k: v for k, v in config.items() if k != "type"}
    return _REGISTRY[agg_type](**cfg)


__all__ = [
    "BaseAggregator",
    "AggregatorOutput",
    "build_aggregator",
    "PathMambaAggregator",
    "PathMambaMemAggregator",
]
