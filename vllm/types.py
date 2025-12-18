import enum


class LinearForwardType(enum.Enum):
    # For llama
    QKV = enum.auto()
    KV = enum.auto()
    PROJ = enum.auto()
    GATE_UP = enum.auto()
    DOWN = enum.auto()
    OTHER = enum.auto()


class HeteroTensorType(enum.Enum):
    WGT_CPU = enum.auto()
    WGT_GPU = enum.auto()
    WGT_MIXED = enum.auto()
    KV_CPU = enum.auto()
    KV_GPU = enum.auto()
    I_CPU = enum.auto()
    I_GPU = enum.auto()
