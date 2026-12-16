"""R2SL v1.0: Replicated Residual Subspace Learning (research branch of GRAFT).

Production layout of the normative reference in docs/r2sl/spec_v1.0/reference/r2sl_reference.py.
Candidate maps, screening, fitting and certification stay in separate modules, as the spec asks.
"""
from .model import R2SLRegressor  # noqa: F401
from .config import VERSION, CONFIG, config_hash  # noqa: F401
