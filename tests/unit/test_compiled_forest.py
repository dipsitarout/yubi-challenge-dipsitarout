import numpy as np
import pandas as pd

from illiquid_val.features.builder import FEATURES
from illiquid_val.models.quantile_gbm import QuantileGBM


def test_compiled_forest_matches_sklearn_including_nans():
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=list(FEATURES))
    df.iloc[rng.random(n) < 0.2, 3] = np.nan  # missing values exercise missing_go_to_left
    df.iloc[rng.random(n) < 0.3, 8] = np.nan
    y = df.iloc[:, 0].fillna(0) * 3 + rng.standard_t(3, n) * (1 + np.abs(df.iloc[:, 1]))
    m = QuantileGBM(max_iter=60).fit(df, y.to_numpy())
    test = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=list(FEATURES))
    test.iloc[::7, 3] = np.nan
    a = m.compiled.predict(m._X(test))
    b = m.predict_sklearn(test)
    assert np.abs(a - b).max() < 1e-9
    # dispatch: small and large batches give the same answer
    np.testing.assert_allclose(m.predict(test.iloc[:10]), m.predict(test)[:10], atol=1e-9)
