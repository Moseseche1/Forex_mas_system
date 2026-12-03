# Exness MT5 Instrument Intelligence — Phase 2

## Purpose

Discover the FX instruments exposed by the user's connected Exness MT5
terminal and capture the broker-specific contract metadata required for
risk-aware research. The service reads an existing terminal session; it does
not log in, select symbols, submit orders, or modify positions.

## Captured fields

- Exact broker symbol name (including suffixes such as `m`).
- Base, profit and margin currencies.
- Digits, point and inferred pip size.
- Trade tick size and loss-side tick value.
- Generic tick-value fallback, explicitly tagged when the broker does not
  expose a usable loss-side value.
- Contract size and minimum/maximum/step volume constraints.
- Trade mode, bid/ask, spread in price and pips, quote age.
- Validation errors and research eligibility.

## Eligibility policy

An instrument is research-eligible only when required FX currency metadata,
tick/contract economics, volume constraints, enabled trade mode, and a fresh,
valid bid/ask quote are available. A quote older than the configured 15-second
threshold, a future timestamp, missing quote, disabled symbol, or malformed
contract field blocks the instrument.

The catalogue filter uses MT5's base and profit currency metadata rather than
assuming a six-character symbol name, so broker suffixes remain intact. Known
metal and crypto asset codes are excluded from the FX universe.

## Safety boundaries

- Read-only MT5 API calls only: terminal initialization, symbol catalogue,
  symbol information and tick information.
- No `order_send`, order modification, close, delete, login, or symbol
  selection call exists in this service.
- Every result reports `live_execution_enabled=false` and
  `orders_submitted=0`.
- Research eligibility is not trade approval and does not imply portfolio
  evidence verification.
- The generic tick value fallback is visibly labelled but blocks research
  eligibility. A valid loss-side tick value is required before a symbol can
  enter the research universe.
- Instrument metadata must be refreshed at decision time; cached values must
  not be treated as permanent broker truth.

## Next validation

Run tests on CI, then on the actual Exness demo terminal on Windows. Reconcile
the discovered symbol list and metadata against MT5 Market Watch / Specification
for representative non-JPY, JPY, and suffix-bearing pairs. Only after that
should the data feed and adaptive sizing layer consume these records.
