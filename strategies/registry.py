"""
Strategy Registry and Factory.
Enables pluggable strategy registration via decorator and dynamic instantiation.
"""
import logging
from typing import Dict, Type, List, Optional
from strategies.base import BaseStrategy

logger = logging.getLogger("stock_app.strategies")


class StrategyRegistry:
    """Central registry for discovering and instantiating strategies"""

    _registry: Dict[str, Type[BaseStrategy]] = {}

    @classmethod
    def register(cls, name: str, category: Optional[str] = None):
        """Decorator to register a strategy class with a unique identifier"""
        def decorator(subclass: Type[BaseStrategy]):
            cls._registry[name.lower()] = subclass
            return subclass
        return decorator

    @classmethod
    def register_class(cls, name: str, subclass: Type[BaseStrategy]):
        """Directly register a strategy class"""
        cls._registry[name.lower()] = subclass

    @classmethod
    def get_strategy(cls, name: str, **kwargs) -> BaseStrategy:
        """Instantiate a registered strategy by name"""
        normalized_name = name.lower()
        if normalized_name not in cls._registry:
            raise ValueError(f"Unknown strategy: '{name}'. Available: {list(cls._registry.keys())}")
        return cls._registry[normalized_name](**kwargs)

    @classmethod
    def list_strategies(cls) -> List[str]:
        """List all currently registered strategy identifiers"""
        return list(cls._registry.keys())

    _OPTIONAL_ML_STRATEGIES = frozenset({"timesfm", "timestral", "moirai"})

    @classmethod
    def create_strategies(cls, names: List[str], *, strict: bool = True) -> List[BaseStrategy]:
        """Instantiate multiple strategies from a list of names.

        Optional ML strategies may degrade gracefully when heavy model backends are
        unavailable, whereas unknown or retired strategy keys fail loudly when
        ``strict=True`` so stale configuration is never silently dropped.
        """
        strategies = []
        for name in names:
            normalized_name = str(name or "").strip().lower()
            if not normalized_name:
                continue
            if normalized_name not in cls._registry:
                if normalized_name in cls._OPTIONAL_ML_STRATEGIES or not strict:
                    logger.error(
                        "❌ 初始化策略 '%s' 失敗: strategy backend unavailable (available=%s)",
                        name,
                        list(cls._registry.keys()),
                    )
                    continue
                raise ValueError(
                    f"Unknown or retired strategy '{name}' in ENABLED_STRATEGIES. "
                    f"Available: {list(cls._registry.keys())}. "
                    "Use 'ma_pullback' for the MA60/MA120 trend pullback strategy."
                )
            try:
                strat = cls.get_strategy(normalized_name)
                strategies.append(strat)
            except Exception as e:
                if normalized_name in cls._OPTIONAL_ML_STRATEGIES or not strict:
                    logger.error(f"❌ 初始化策略 '{name}' 失敗: {e}")
                    continue
                raise
        return strategies


# Shorthand alias
register_strategy = StrategyRegistry.register
