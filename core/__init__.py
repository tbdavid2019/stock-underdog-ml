"""
Core module for stock-underdog-ml.
Contains device management, centralized configuration, and core utilities.
"""

__all__ = ["DeviceManager", "MarketCalendar"]


def __getattr__(name: str):
    """Lazily load heavy core helpers (such as PyTorch DeviceManager) on access."""
    if name == "DeviceManager":
        from core.device import DeviceManager
        return DeviceManager
    if name == "MarketCalendar":
        from core.market_calendar import MarketCalendar
        return MarketCalendar
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
