"""Bundle adjustment on pi4 predictions.

problem.py  pi4 output -> landmarks, observations, intrinsics; and back (`refine`)
solver.py   Levenberg-Marquardt with a Schur complement; knows nothing about pi4
metrics.py  camera trajectory error
"""

from .problem import BAConfig, BAProblem, build_problem, refine
from .solver import BAResult, bundle_adjustment

__all__ = ["BAConfig", "BAProblem", "BAResult", "build_problem", "bundle_adjustment", "refine"]
