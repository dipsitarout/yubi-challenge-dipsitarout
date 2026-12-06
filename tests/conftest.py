import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from illiquid_val.data.io import build_market  # noqa: E402
from illiquid_val.data.synthetic import SimConfig, generate  # noqa: E402
from illiquid_val.pipeline import PipelineConfig, run_pipeline  # noqa: E402

SMALL = dict(n_issuers=70, n_days=170)
FAST = PipelineConfig(gbm_iter=80)


def make_market(seed=11, **kw):
    cfg = SimConfig(seed=seed, **{**SMALL, **kw})
    f = generate(cfg)
    return build_market(f["bonds"], f["trades"], f["govt_curve"], f["truth_trades"], f["truth_snapshot"]), f


@pytest.fixture(scope="session")
def small_market():
    return make_market()


@pytest.fixture(scope="session")
def small_result(small_market):
    market, _ = small_market
    return run_pipeline(market, FAST)
