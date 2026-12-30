"""Replay only committed token IDs. Never round-trip a prefix through text."""
from dataclasses import dataclass, field
from time import monotonic_ns


@dataclass
class Sequence:
    inputs: list
    limit: int
    confirmed: list = field(default_factory=list)
    finished: bool = False


class Journal:
    def __init__(self, ids, count, extra):
        self.rows = [Sequence(ids, count)]
        for job in extra:
            self.admit(job)

    def admit(self, job):
        self.rows.append(Sequence(job["input"], job["count"]))

    def commit(self, seq, token):
        row = self.rows[seq]
        if row.finished or len(row.confirmed) >= row.limit:
            raise ValueError("Duplicate completion or excess token")
        row.confirmed.append(token)

    def restore(self, group, started, attempts):
        """Rebuild KV on the admitted group, one unfinished sequence at a time."""
        rows = []
        for state in self.rows:
            remaining = state.limit - len(state.confirmed)
            if remaining and not state.finished:
                try:
                    row = group.generate(None, remaining,
                                         replay_ids=state.inputs + state.confirmed)
                except (ConnectionError, TimeoutError):
                    # Retain the second attempt's confirmed prefix, even if the
                    # transport disappeared before its final stage report.
                    if group.journal is not self:
                        state.confirmed.extend(group.journal.rows[0].confirmed)
                    raise
                state.confirmed.extend(row["tokens"])
                state.finished = True
            tokens = state.confirmed
            rows.append(dict(tokens=tokens, text=group.tokens.decode(tokens), input_ids=state.inputs))
        return dict(**rows[0], batch=rows[1:], profile=[], thermal={}, stage_decode_ns=None,
                    stage_first_token_ns=None, ttft_s=None, decode_tps=None, total_s=None,
                    tps=None, aggregate_tps=None, interval_s=dict(p50=None,p95=None,p99=None),
                    slow_decode_position=None,
                    recovery=dict(attempts=attempts, elapsed_ns=monotonic_ns()-started,
                                  sequences=len(rows), kv="replay"))
