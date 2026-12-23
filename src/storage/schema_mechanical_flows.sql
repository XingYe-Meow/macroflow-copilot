-- MacroFlow Copilot — Incremental Mechanical Flows & Efficiency Schema (v3.0 / RFC-001)
-- Loaded idempotently alongside core 6-table schema.sql (zero modification to schema.sql).

CREATE TABLE IF NOT EXISTS market_efficiency_metrics (
    symbol VARCHAR NOT NULL,                 -- Canonical symbol: 'SPY', 'QQQ', 'BTC', 'MU' (forbidden: '^SPX')
    timeframe VARCHAR NOT NULL,              -- '1H', '4H', '1D'
    observation_ts TIMESTAMPTZ NOT NULL,     -- Bar open UTC timestamp
    release_timestamp TIMESTAMPTZ NOT NULL,  -- Bar close completion UTC timestamp (bi-temporal PIT)
    e_path DOUBLE NOT NULL,                  -- Raw path efficiency in [0, 1]
    e_path_norm DOUBLE NOT NULL,             -- Random-walk normalized path efficiency = 2 * sqrt(N) * e_path
    e_liq DOUBLE NOT NULL,                   -- Orthogonal volume-price elasticity rolling percentile in [0, 1]
    a_time DOUBLE NOT NULL,                  -- Temporal urgency asymmetry in [-1, 1]
    a_vol DOUBLE NOT NULL,                   -- Volume-price friction asymmetry in [-1, 1]
    regime VARCHAR NOT NULL,                 -- 'VACUUM_TREND' | 'HEAVY_PUSH_EXHAUST' | 'WALL_ABSORPTION' | 'THIN_CHOP_FILTER' | 'TRANSITION'
    PRIMARY KEY (symbol, timeframe, observation_ts)
);

-- BEGIN RFC-002
-- RFC-002: additive, offline-only migration.
CREATE TABLE IF NOT EXISTS crypto_venue_metrics (
    venue VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    quote_ccy VARCHAR NOT NULL,
    observation_ts TIMESTAMPTZ NOT NULL,
    release_timestamp TIMESTAMPTZ NOT NULL,
    spot_price DOUBLE NOT NULL,
    oi_usd DOUBLE NOT NULL,
    oi_btc DOUBLE NOT NULL,
    funding_rate_interval DOUBLE NOT NULL,
    funding_interval_hours INTEGER NOT NULL,
    bid_depth_2pct_usd DOUBLE,
    ask_depth_2pct_usd DOUBLE,
    funding_rate_ann DOUBLE NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (venue, symbol, quote_ccy, observation_ts, release_timestamp),
    CHECK (release_timestamp >= observation_ts)
);

CREATE TABLE IF NOT EXISTS crypto_etf_daily_flows (
    ticker VARCHAR NOT NULL,
    observation_date DATE NOT NULL,
    release_timestamp TIMESTAMPTZ NOT NULL,
    net_flow_usd DOUBLE NOT NULL,
    aum_usd DOUBLE,
    provider VARCHAR NOT NULL DEFAULT 'CSV',
    ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, observation_date, release_timestamp),
    CHECK (release_timestamp >= ((observation_date + INTERVAL '36 hours') AT TIME ZONE 'UTC'))
);
-- END RFC-002

-- BEGIN RFC-003
CREATE TABLE IF NOT EXISTS us_option_chain_snapshots (
    symbol VARCHAR NOT NULL CHECK (symbol IN ('SPX', 'SPY')),
    observation_ts TIMESTAMPTZ NOT NULL,
    release_timestamp TIMESTAMPTZ NOT NULL,
    observation_date DATE NOT NULL,
    provider VARCHAR NOT NULL,
    spot_price DOUBLE NOT NULL CHECK (spot_price > 0 AND isfinite(spot_price)),
    contracts_json JSON NOT NULL,
    contract_count INTEGER NOT NULL CHECK (contract_count > 0),
    content_hash VARCHAR NOT NULL,
    metadata JSON NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (symbol, observation_ts, release_timestamp),
    CHECK (release_timestamp >= observation_ts),
    CHECK (json_array_length(contracts_json) = contract_count)
);
-- END RFC-003
