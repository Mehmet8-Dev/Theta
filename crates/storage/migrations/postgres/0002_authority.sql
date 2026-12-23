ALTER TABLE cluster_state ADD COLUMN ca_fingerprint bytea CHECK(octet_length(ca_fingerprint)=32);
CREATE UNIQUE INDEX one_current_certificate ON certificates(node_id) WHERE revoked_at IS NULL;
