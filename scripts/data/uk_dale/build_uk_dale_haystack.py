#!/usr/bin/env python3
"""Thin CLI wrapper around src.datasets.uk_dale_haystack.generation.generator."""
from src.datasets.uk_dale_haystack.generation import generator as _g

if __name__ == "__main__":
    _g  # exercise import; the module's __main__ block runs when invoked directly
    import runpy
    runpy.run_module(
        "src.datasets.uk_dale_haystack.generation.generator", run_name="__main__"
    )
