"""Locked R2SL v1.0 constants (docs/r2sl/spec_v1.0/CONFIG.json). Changing any value is a new version."""
import hashlib
import json

VERSION = "1.0"
LAM = 0.1            # ridge on standardized columns
CAP = 16.0           # capped squared loss L
DELTA = 0.05         # per-fit certificate level
GAMMAS = (0.25, 0.5, 0.75, 1.0)
TOP_K = 3
MAX_COLUMNS = 128
CLIP = 5.0
HINGES = (0.25, 0.5, 0.75)
RFF = 128
SPLIT_SEED_OFFSET = 104729
SPLIT = dict(B0=0.55, A=0.125, B=0.125)
MIN_N = 200
MIN_C = 30
GROUP_SEED_OFFSET = 1009
RANDOM_VARIANT_SEED_OFFSET = 2027
GROUPS = ("intercept", "rank_linear", "hinge", "pair", "rff", "raw_linear")
VARIANTS = ("full", "single", "random", "no_select", "fixed_rff", "fixed_linear")
MODES = ("strict", "explore")

CONFIG = dict(version=VERSION, lam=LAM, cap=CAP, delta=DELTA, gammas=list(GAMMAS), top_k=TOP_K,
              max_columns=MAX_COLUMNS, clip=CLIP, hinges=list(HINGES), rff=RFF, split=SPLIT,
              split_seed_offset=SPLIT_SEED_OFFSET, min_n=MIN_N, min_c=MIN_C, group_seed_offset=GROUP_SEED_OFFSET,
              groups=list(GROUPS), certificate="empirical_bernstein_bonferroni")


def config_hash(extra=None):
    blob = json.dumps({**CONFIG, **(extra or {})}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
