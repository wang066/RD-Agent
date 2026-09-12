# -*- coding: utf-8 -*-
"""Host-side unit smoke for batch-2 pure modules (no rdagent imports).

Covers _output_contract.validate_factor_frame (accept + every rejection
reason) and static_future_scan (negative shift / bfill / centered rolling /
clean). Direction normalization and the screen run inside the container
smoke (they import rdagent).
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("_output_contract", HERE / "_output_contract.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)


def base_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [20180131, 20180131, 20180228, 20180228],
            "ts_code": ["A", "B", "A", "B"],
            "factor_value": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_validate() -> None:
    ok, why = oc.validate_factor_frame(base_frame(), start_date=20180101, end_date=20180201 + 27)
    assert ok, why
    ok, why = oc.validate_factor_frame(base_frame().drop(columns=["ts_code"]), start_date=20180101, end_date=20180228)
    assert not ok and "missing required columns" in why
    dup = pd.concat([base_frame(), base_frame().iloc[[0]]])
    ok, why = oc.validate_factor_frame(dup, start_date=20180101, end_date=20180228)
    assert not ok and "duplicated" in why
    inf = base_frame()
    inf.loc[0, "factor_value"] = np.inf
    ok, why = oc.validate_factor_frame(inf, start_date=20180101, end_date=20180228)
    assert not ok and "non-finite" in why
    const = base_frame()
    const["factor_value"] = 7.0
    ok, why = oc.validate_factor_frame(const, start_date=20180101, end_date=20180228)
    assert not ok and "constant" in why
    out_of_range = base_frame()
    out_of_range["trade_date"] = [20190131, 20190131, 20190228, 20190228]
    ok, why = oc.validate_factor_frame(out_of_range, start_date=20180101, end_date=20180228)
    assert not ok and "outside window" in why
    allnan = base_frame()
    allnan["factor_value"] = np.nan
    ok, why = oc.validate_factor_frame(allnan, start_date=20180101, end_date=20180228)
    assert not ok and "no numeric" in why
    ok, why = oc.validate_factor_frame(base_frame().iloc[:0], start_date=20180101, end_date=20180228)
    assert not ok and "empty" in why
    print("validate_factor_frame OK (accept + 8 rejection reasons)")


def test_static_scan() -> None:
    hits = oc.static_future_scan("df['f'] = df.groupby('ts_code')['close'].shift(-1)")
    assert any("negative shift" in h for h in hits)
    hits = oc.static_future_scan("df['f'] = df['x'].bfill()")
    assert any("backward fill" in h for h in hits)
    hits = oc.static_future_scan("df['f'] = df['x'].rolling(20, center=True).mean()")
    assert any("centered rolling" in h for h in hits)
    assert oc.static_future_scan("df['f'] = df.groupby('ts_code')['close'].shift(1)") == []
    assert oc.static_future_scan(None) == []
    print("static_future_scan OK (3 hits + 2 clean)")


if __name__ == "__main__":
    test_validate()
    test_static_scan()
    print("\nBATCH-2 HOST UNIT SMOKE PASSED")
