from types import SimpleNamespace
from services.mt5_portfolio import MT5PortfolioProvider, MT5Unavailable


class FakeMT5:
    POSITION_TYPE_BUY = 0
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1

    def __init__(self, positions=None):
        self.positions = positions or []
        self.closed = False

    def initialize(self): return True
    def terminal_info(self): return SimpleNamespace(connected=True, build=5000)
    def account_info(self):
        return SimpleNamespace(balance=1000.0, equity=990.0, margin=20.0,
            margin_free=970.0, currency="USD", server="Exness-MT5Trial",
            company="Exness", login=123456, profit=-10.0, margin_level=4950.0)
    def positions_get(self): return self.positions
    def order_calc_profit(self, order_type, symbol, volume, entry, stop):
        return -abs(entry-stop)*100000*volume
    def shutdown(self): self.closed = True
    def last_error(self): return (-1, "fake error")


def test_snapshot_reads_account_and_positions_without_execution(tmp_path):
    position = SimpleNamespace(symbol="EURUSD", volume=0.1, price_open=1.1,
        sl=1.095, type=0, profit=-2.0)
    fake = FakeMT5([position])
    provider = MT5PortfolioProvider(fake, str(tmp_path/"portfolio.sqlite3"))
    result = provider.snapshot()
    assert result["account"]["equity"] == 990.0
    assert result["open_positions_count"] == 1
    assert result["position_risk_complete"] is True
    assert result["open_risk_fraction"] > 0
    assert result["portfolio_evidence_verified"] is False
    assert result["live_execution_enabled"] is False
    assert result["orders_submitted"] == 0
    assert fake.closed is True


def test_missing_stop_makes_open_risk_unverified(tmp_path):
    position = SimpleNamespace(symbol="EURUSD", volume=0.1, price_open=1.1,
        sl=0.0, type=0, profit=0.0)
    result = MT5PortfolioProvider(FakeMT5([position]), str(tmp_path/"portfolio.sqlite3")).snapshot()
    assert result["position_risk_complete"] is False
    assert result["open_risk_fraction"] is None
    assert result["portfolio_evidence_verified"] is False


def test_failed_terminal_connection_fails_closed(tmp_path):
    fake = FakeMT5()
    fake.terminal_info = lambda: SimpleNamespace(connected=False)
    try:
        MT5PortfolioProvider(fake, str(tmp_path/"portfolio.sqlite3")).snapshot()
        assert False, "Expected MT5Unavailable"
    except MT5Unavailable:
        assert fake.closed is True


def test_unavailable_package_is_not_silently_replaced(tmp_path, monkeypatch):
    provider = MT5PortfolioProvider(None, str(tmp_path/"portfolio.sqlite3"))
    monkeypatch.setattr("services.mt5_portfolio.sys.platform", "linux")
    try:
        provider.snapshot()
        assert False, "Expected MT5Unavailable"
    except MT5Unavailable as exc:
        assert "Windows" in str(exc)


def test_period_coverage_requires_full_period_and_bounded_sampling_gaps():
    from datetime import datetime, timedelta, timezone

    start = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)
    stamps = [(start + timedelta(seconds=60 * i)).isoformat() for i in range(3)]
    complete = MT5PortfolioProvider._period_coverage(
        stamps, start, start + timedelta(seconds=120)
    )
    assert complete["complete_observed_coverage"] is True
    assert complete["sample_count"] == 3
    assert complete["max_observation_gap_seconds"] == 60.0

    gap = MT5PortfolioProvider._period_coverage(
        [stamps[0], (start + timedelta(seconds=180)).isoformat()],
        start, start + timedelta(seconds=180)
    )
    assert gap["complete_observed_coverage"] is False
    assert gap["max_observation_gap_seconds"] == 180.0

    late_start = MT5PortfolioProvider._period_coverage(
        stamps[1:], start, start + timedelta(seconds=120)
    )
    assert late_start["complete_observed_coverage"] is False


def test_equity_history_exposes_daily_and_weekly_coverage_without_claiming_broker_history(tmp_path):
    from datetime import datetime, timezone

    provider = MT5PortfolioProvider(FakeMT5(), str(tmp_path / "portfolio.sqlite3"))
    now = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    history = provider._record_equity("account-hash", 990.0, now)

    assert history["daily_observation_coverage"]["complete_observed_coverage"] is False
    assert history["weekly_observation_coverage"]["complete_observed_coverage"] is False
    assert history["history_scope"] == "olympus_observed_samples_only"
    assert history["complete_broker_period_history"] is False
    assert history["portfolio_evidence_verified"] is False
