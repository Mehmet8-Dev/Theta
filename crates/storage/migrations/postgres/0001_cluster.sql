CREATE TABLE cluster_state (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    epoch bigint NOT NULL DEFAULT 0 CHECK (epoch >= 0)
);
INSERT INTO cluster_state DEFAULT VALUES;

CREATE TABLE nodes (
    node_id uuid PRIMARY KEY,
    paired_at timestamptz NOT NULL DEFAULT now(),
    revoked_at timestamptz
);
CREATE TABLE certificates (
    fingerprint bytea PRIMARY KEY CHECK (octet_length(fingerprint) = 32),
    node_id uuid NOT NULL REFERENCES nodes,
    expires_at timestamptz NOT NULL,
    revoked_at timestamptz
);
CREATE TABLE runs (
    run_id uuid PRIMARY KEY,
    request_id uuid NOT NULL UNIQUE,
    plan_hash bytea NOT NULL CHECK (octet_length(plan_hash) = 32),
    epoch bigint NOT NULL CHECK (epoch > 0),
    status text NOT NULL CHECK (status IN ('Pending','Preparing','Running','Cancelling',
        'Completed','Cancelled','Failed','Interrupted')),
    created_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz
);
CREATE INDEX runs_unfinished ON runs(epoch)
    WHERE status IN ('Pending','Preparing','Running','Cancelling');
CREATE TABLE run_members (
    run_id uuid NOT NULL REFERENCES runs,
    node_id uuid NOT NULL REFERENCES nodes,
    rank integer NOT NULL CHECK (rank >= 0),
    PRIMARY KEY (run_id, node_id),
    UNIQUE (run_id, rank)
);
CREATE TABLE benchmark_samples (
    run_id uuid NOT NULL,
    node_id uuid NOT NULL,
    seq bigint NOT NULL CHECK (seq >= 0),
    elapsed_us bigint NOT NULL CHECK (elapsed_us >= 0),
    payload_bytes bigint NOT NULL CHECK (payload_bytes BETWEEN 1 AND 16777216),
    verified boolean NOT NULL,
    PRIMARY KEY (run_id,node_id,seq),
    FOREIGN KEY (run_id,node_id) REFERENCES run_members
);
CREATE TABLE audit_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    occurred_at timestamptz NOT NULL DEFAULT now(),
    epoch bigint NOT NULL,
    event_type text NOT NULL
);
