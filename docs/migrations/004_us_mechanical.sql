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
