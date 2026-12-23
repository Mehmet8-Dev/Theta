CREATE TABLE device (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    node_id BLOB NOT NULL CHECK(length(node_id) = 16),
    key_alias TEXT NOT NULL,
    last_epoch INTEGER NOT NULL DEFAULT 0 CHECK(last_epoch >= 0),
    user_limit_bytes INTEGER NOT NULL CHECK(user_limit_bytes >= 0),
    charging_only INTEGER NOT NULL DEFAULT 1 CHECK(charging_only IN (0,1))
) STRICT;
CREATE TABLE shard_cache (
    content_hash BLOB PRIMARY KEY CHECK(length(content_hash) = 32),
    size_bytes INTEGER NOT NULL CHECK(size_bytes > 0),
    verified_at_ms INTEGER NOT NULL
) STRICT;
