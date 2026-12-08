# Market Data Reliability Intelligence — Phase 12

## Purpose
Add a read-only quality layer above the local Exness MT5 candle adapter. It classifies known closure gaps, flags unexplained gaps, checks capture freshness, and compares repeated captures for historical candle revisions.

## Session and closure policy
The service does not guess broker sessions from timestamps. Supply explicit timezone-aware ISO-8601 UTC intervals in the closed_intervals_utc argument. A gap is classified as a configured session closure only when the entire missing interval is covered by one supplied closure interval. Partial overlap, unknown holidays, DST changes, and broker-specific breaks remain unclassified and require review. Update the calendar for the broker server's actual schedule.

No candle is forward-filled, interpolated, or fabricated. Existing adapter validation errors make the report degraded. A stale capture or unexplained gap produces hold_for_review.

## Repeated capture comparison
compare_candle_captures(previous, current) requires exact symbol, timeframe, and source identity. It reports new/removed bars and detects changes to already-captured closed candles. Identical captures are labelled unchanged_capture; matching overlapping history with new bars is consistent_progress; revised history is held for review.

This is a comparison primitive, not a persistent history database or a claim that the broker never revises candles. A later phase may add durable capture storage after local terminal validation is established.

## Safety and validation boundary
- Pure analysis of caller-supplied MT5 candle payloads; no terminal calls.
- No login, symbol selection, order submission, modification, close, or delete methods.
- No cross-broker or synthetic fallback.
- All outputs state approval_ready=false, live_execution_enabled=false, and orders_submitted=0.
- Tests use deterministic fixtures. They do not validate the user's live Exness server calendar, DST schedule, or actual terminal feed.
