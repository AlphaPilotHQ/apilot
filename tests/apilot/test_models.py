from datetime import datetime

import pytest
from apilot.models import BarData


class TestBarData:
    def test_bar_data_fields_readable_as_attributes(self):
        """策略里 bar.close 与 bar.get("close") 同源；不存在的列报 AttributeError 而非静默 None。"""
        bar = BarData(
            datetime=datetime(2023, 1, 1),
            instrument_id="BTC-USDC-PERP",
            fields={"close": 100.0},
        )

        assert bar.close == 100.0
        with pytest.raises(AttributeError):
            _ = bar.vwap
