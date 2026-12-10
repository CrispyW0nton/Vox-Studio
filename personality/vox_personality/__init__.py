"""Vox Studio personality engine: measure how a character really talks, then direct new lines to match.

Stages: corpus (clip lists) -> analysis (Vox delivery engine + emotion2vec+) -> profile (personality profile,
delivery recipes, render map) -> layering (sentence plans) and selection (typical references, take picking).
Run `python -m vox_personality --help` from the `personality` folder.
"""
__version__ = "2.0.0"
