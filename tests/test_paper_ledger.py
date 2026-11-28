from core.paper_ledger import PaperLedger
import pytest

def test_paper_ledger_persists_and_closes(tmp_path):
    path=str(tmp_path/"paper.sqlite3")
    ledger=PaperLedger(path)
    position=ledger.create_position(
        symbol="EURUSD",side="long",volume_lots=.1,entry_price=1.1,
        stop_price=1.099,target_price=1.102,tick_size=.0001,
        tick_value_per_lot=10,commission_per_lot=7,risk_budget=1,
        estimated_loss=.9
    )
    assert position["status"]=="open"
    reopened=PaperLedger(path)
    assert reopened.get_position(position["id"])["symbol"]=="EURUSD"
    closed=reopened.close_position(position["id"],1.101)
    assert closed["status"]=="closed"
    assert closed["realized_pnl"]==pytest.approx(9.3)
    assert reopened.realized_pnl_since("2000-01-01T00:00:00+00:00")==pytest.approx(9.3)
    with pytest.raises(ValueError):
        reopened.close_position(position["id"],1.102)

def test_paper_ledger_missing_position(tmp_path):
    ledger=PaperLedger(str(tmp_path/"paper.sqlite3"))
    assert ledger.close_position("not-found",1.2) is None

def test_daily_equity_baseline_is_immutable(tmp_path):
    ledger=PaperLedger(str(tmp_path/"paper.sqlite3"))
    assert ledger.get_or_set_day_start_equity("2026-11-11",1000)==1000
    assert ledger.get_or_set_day_start_equity("2026-11-11",5000)==1000
    assert ledger.get_or_set_day_start_equity("2026-11-12",5000)==5000


def test_mark_to_market_and_event_audit(tmp_path):
    ledger = PaperLedger(str(tmp_path / "paper.sqlite3"))
    position = ledger.create_position(
        symbol="EURUSD", side="long", volume_lots=.1, entry_price=1.1,
        stop_price=1.09, target_price=None, tick_size=.0001,
        tick_value_per_lot=10, commission_per_lot=0, risk_budget=1,
        estimated_loss=1
    )
    ledger.update_marks({"EURUSD": 1.099})
    snapshot = ledger.risk_snapshot("2000-01-01T00:00:00+00:00")
    assert snapshot["mark_data_valid"] is True
    assert snapshot["unrealized_pnl"] == pytest.approx(-10.0)
    assert snapshot["open_risk"] == pytest.approx(1.0)
    event_types = [event["event_type"] for event in ledger.recent_events()]
    assert "position_opened" in event_types
    assert "mark_updated" in event_types


def test_stale_mark_is_rejected_for_risk_calculation(tmp_path):
    ledger = PaperLedger(str(tmp_path / "paper.sqlite3"))
    ledger.create_position(
        symbol="EURUSD", side="long", volume_lots=.1, entry_price=1.1,
        stop_price=1.09, target_price=None, tick_size=.0001,
        tick_value_per_lot=10, commission_per_lot=0, risk_budget=1,
        estimated_loss=1
    )
    ledger.update_marks({"EURUSD": 1.1}, observed_at="2000-01-01T00:00:00+00:00")
    snapshot = ledger.risk_snapshot("2000-01-01T00:00:00+00:00", max_mark_age_seconds=60)
    assert snapshot["mark_data_valid"] is False
    assert snapshot["total_pnl"] is None
