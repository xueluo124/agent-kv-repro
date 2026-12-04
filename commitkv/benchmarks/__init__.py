"""Benchmark 注册表。"""

from benchmarks.gpqa import GPQA
from benchmarks.math500 import MATH500
from benchmarks.frames import FramesBaseline, FramesSocrates
from benchmarks.bamboogle import Bamboogle
from benchmarks.aime25 import AIME25

REGISTRY = {
    "gpqa": GPQA,
    "math500": MATH500,
    "frames_baseline": FramesBaseline,
    "frames_socrates": FramesSocrates,
    "bamboogle": Bamboogle,
    "aime25": AIME25,
}


def get_benchmark(name):
    if name not in REGISTRY:
        raise KeyError(f"unknown benchmark: {name}. 可选: {list(REGISTRY)}")
    return REGISTRY[name]()
