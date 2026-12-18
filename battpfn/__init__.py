"""BattPFN: a foundation model for lifetime qualification of battery cells with interpretable uncertainty."""
__version__ = "1.0.0"
__all__ = ["BattPFN", "Prediction", "load_cells"]


def __getattr__(name):                     # import torch only when the prediction interface is used
    if name in __all__:
        from . import predict
        return getattr(predict, name)
    raise AttributeError(name)
