"""Deterministic programmatic generators for 4 stateful distributed-log auditing families.

Designed specifically for hybrid Mamba-2 + Attention reasoning models (Nemotron-3.5-Lightning-30B-A3B):
1. kv_tx       : Interleaved transactional KV store logs (BEGIN/SET/ADD/DEL/SAVEPOINT/ROLLBACK/COMMIT/ABORT)
2. rbac_audit  : Chronological IAM/RBAC policy logs (GROUP_ADD/GROUP_REM/GRANT/REVOKE/DENY/CLEAR_DENY/EXPIRE)
3. incident_rca: Microservice dependency cascade logs with deploy faults, config flips, retries, and red herrings
4. flag_rollout: Feature-flag & canary config rollout logs (DEFAULT/RULE/OVERRIDE/KILLSWITCH/USER_TIER/REGION)

ID items use compact key=value logs (20-34 lines).
OOD items use ~2.2x longer logs (48-74 lines), unseen syslog/prose syntax, and deeper rollback/cascade chains.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

FAMILIES = ("kv_tx", "rbac_audit", "incident_rca", "flag_rollout")


@dataclass(frozen=True)
class LogItem:
    item_id: str
    family: str
    seed: int
    ood: bool
    log_format: str
    prompt: str
    answer: str
    trace: str
    spec_hash: str
    metadata: dict[str, Any]


def _spec_hash(family: str, spec: dict[str, Any]) -> str:
    blob = json.dumps({"family": family, "spec": spec}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _fmt_ts(idx: int) -> str:
    sec = idx * 3
    return f"12:{(sec // 60):02d}:{(sec % 60):02d}"


def _noise_line(rng: random.Random, ts: str, ood: bool) -> str:
    svc = rng.choice(("metrics-agent", "healthcheck", "dns-sync", "gc-worker", "telemetry", "load-balancer", "cron-d"))
    lat = rng.randint(2, 48)
    cpu = rng.randint(12, 84)
    if ood:
        return f"[{ts}] INFO  {svc} :: heartbeat ok (latency={lat}ms, cpu={cpu}%, queue=0)"
    return f"ts={ts} level=INFO svc={svc} event=HEARTBEAT latency_ms={lat} cpu_pct={cpu}"


# ---------------------------------------------------------------------------
# 1. KV_TX: Interleaved Transactional KV Store with Savepoints & Rollbacks
# ---------------------------------------------------------------------------
def generate_kv_tx(seed: int, ood: bool = False, *, long_id: bool = False) -> LogItem:
    hard = ood or long_id
    rng = random.Random(seed)
    keys = [f"k_{c}" for c in ("alpha", "beta", "gamma", "delta", "eps", "zeta")[: (6 if hard else 4)]]
    target_key = rng.choice(keys)
    committed: dict[str, int | None] = {k: rng.randint(5, 40) for k in keys}
    init_committed = dict(committed)

    n_tx = rng.randint(7, 9) if hard else rng.randint(4, 5)
    noise_rate = 0.38 if hard else 0.22

    lines: list[str] = []
    ts_idx = 0
    # Emit initial snapshot
    init_parts = " ".join(f"{k}={v}" for k, v in sorted(init_committed.items()))
    if ood:
        lines.append(f"[{_fmt_ts(ts_idx)}] SNAPSHOT kv-engine :: initial committed state: {init_parts}")
    else:
        lines.append(f"ts={_fmt_ts(ts_idx)} svc=kv-engine event=INIT {init_parts}")
    ts_idx += 1

    active: dict[str, dict[str, Any]] = {}
    trace_steps: list[str] = [f"Initial committed {target_key}={committed[target_key]}."]
    op_log: list[tuple] = []

    tx_counter = 101
    # Schedule concurrent overlapping transactions
    pending_txs = [f"tx_{tx_counter + i}" for i in range(n_tx)]
    idx_pending = 0

    def emit(ev: str, fields: str, prose: str) -> None:
        nonlocal ts_idx
        if rng.random() < noise_rate:
            lines.append(_noise_line(rng, _fmt_ts(ts_idx), ood))
            ts_idx += 1
        if ood:
            lines.append(f"[{_fmt_ts(ts_idx)}] TXLOG kv-engine :: {prose}")
        else:
            lines.append(f"ts={_fmt_ts(ts_idx)} svc=kv-engine event={ev} {fields}")
        ts_idx += 1

    # Ensure multiple transactions interleave cleanly (serializable per-tx write buffer applied on COMMIT)
    while idx_pending < len(pending_txs) or active:
        can_open = idx_pending < len(pending_txs) and len(active) < (3 if hard else 2)
        if can_open and (not active or rng.random() < 0.45):
            tid = pending_txs[idx_pending]
            idx_pending += 1
            active[tid] = {
                "ops": [],  # list of (op, key, val)
                "savepoints": {},  # sp_name -> len(ops)
                "steps_left": rng.randint(3, 4) if hard else rng.randint(2, 3),
                "sp_count": 0,
            }
            emit("BEGIN", f"tx={tid}", f"begin transaction {tid}")
            op_log.append(("BEGIN", tid))
            continue

        tid = rng.choice(sorted(active.keys()))
        st = active[tid]
        if st["steps_left"] > 0:
            st["steps_left"] -= 1
            # Optionally create savepoint or rollback to savepoint
            if st["savepoints"] and rng.random() < (0.30 if ood else 0.20):
                sp = sorted(st["savepoints"].keys())[-1]
                st["ops"] = st["ops"][: st["savepoints"][sp]]
                # Drop any savepoints created after sp
                st["savepoints"] = {k: v for k, v in st["savepoints"].items() if v <= len(st["ops"])}
                emit("ROLLBACK_SP", f"tx={tid} sp={sp}", f"{tid} rolled back to savepoint {sp}")
                op_log.append(("ROLLBACK_SP", tid, sp))
                continue
            if st["sp_count"] < (2 if ood else 1) and len(st["ops"]) >= 1 and rng.random() < 0.35:
                st["sp_count"] += 1
                sp = f"sp{st['sp_count']}"
                st["savepoints"][sp] = len(st["ops"])
                emit("SAVEPOINT", f"tx={tid} sp={sp}", f"{tid} created savepoint {sp}")
                op_log.append(("SAVEPOINT", tid, sp))
                continue

            key = target_key if rng.random() < 0.48 else rng.choice(keys)
            kind = rng.choices(("SET", "ADD", "DEL"), weights=(0.45, 0.43, 0.12), k=1)[0]
            if kind == "SET":
                val = rng.randint(1, 50)
                st["ops"].append(("SET", key, val))
                emit("SET", f"tx={tid} key={key} val={val}", f"{tid} sets {key} = {val}")
                op_log.append(("SET", tid, key, val))
            elif kind == "ADD":
                delta = rng.choice((-9, -6, -4, -3, 2, 3, 5, 7, 11))
                st["ops"].append(("ADD", key, delta))
                emit("ADD", f"tx={tid} key={key} delta={delta:+d}", f"{tid} adjusts {key} by {delta:+d}")
                op_log.append(("ADD", tid, key, delta))
            else:
                st["ops"].append(("DEL", key, None))
                emit("DEL", f"tx={tid} key={key}", f"{tid} deletes {key}")
                op_log.append(("DEL", tid, key))
        else:
            # Finalize transaction: COMMIT (~60%) or ABORT (~40%)
            do_commit = rng.random() < 0.62
            if do_commit:
                emit("COMMIT", f"tx={tid}", f"commit {tid}")
                op_log.append(("COMMIT", tid))
                touched_target = False
                for op, key, val in st["ops"]:
                    if op == "SET":
                        committed[key] = val
                    elif op == "ADD":
                        if committed[key] is not None:
                            committed[key] = committed[key] + val
                    elif op == "DEL":
                        committed[key] = None
                    if key == target_key:
                        touched_target = True
                if touched_target:
                    ops_desc = ", ".join(
                        f"{o}({v})" if v is not None else o for o, k, v in st["ops"] if k == target_key
                    )
                    val_str = "NULL" if committed[target_key] is None else str(committed[target_key])
                    trace_steps.append(f"{tid} COMMIT applies [{ops_desc}] -> {target_key}={val_str}.")
            else:
                emit("ABORT", f"tx={tid}", f"abort {tid} (discard buffered writes)")
                op_log.append(("ABORT", tid))
                if any(k == target_key for _, k, _ in st["ops"]):
                    trace_steps.append(f"{tid} ABORT -> ignored.")
            del active[tid]

    ans = "NULL" if committed[target_key] is None else str(committed[target_key])
    trace_steps.append(f"Final answer: {ans}")

    prompt = (
        "You are auditing a sequential KV transaction log. Rules:\n"
        "- Each transaction buffers its writes (SET, ADD, DEL) until COMMIT.\n"
        "- SAVEPOINT marks a position in that transaction's buffer; ROLLBACK_SP discards writes in that transaction after that savepoint.\n"
        "- ABORT discards all buffered writes of that transaction.\n"
        "- On COMMIT, surviving buffered writes apply in order to the committed state (ADD on a NULL/deleted key stays NULL).\n\n"
        "Log:\n" + "\n".join(lines) + "\n\n"
        f"Question: What is the final committed value of `{target_key}` (integer or NULL)? Be concise.\n"
        "End your response with exactly one line: Final answer: <value>"
    )
    spec = {"init": init_committed, "target": target_key, "ops": op_log, "ood": ood}
    return LogItem(
        item_id=f"kv_tx_{'ood' if ood else 'id'}_{seed}",
        family="kv_tx",
        seed=seed,
        ood=ood,
        log_format="syslog_prose" if ood else "kv_structured",
        prompt=prompt,
        answer=ans,
        trace="\n".join(trace_steps),
        spec_hash=_spec_hash("kv_tx", spec),
        metadata={"n_lines": len(lines), "target_key": target_key},
    )


# ---------------------------------------------------------------------------
# 2. RBAC_AUDIT: Chronological Cloud IAM / RBAC Policy Audit Trail
# ---------------------------------------------------------------------------
def generate_rbac_audit(seed: int, ood: bool = False, *, long_id: bool = False) -> LogItem:
    hard = ood or long_id
    rng = random.Random(seed)
    users = ["alice", "bob", "carol", "dave", "erin"][: (5 if hard else 3)]
    groups = ["eng", "ops", "sec", "ml", "interns"][: (5 if hard else 3)]
    resources = ["prod-db", "billing-api", "model-bucket", "audit-logs"][: (4 if hard else 3)]

    target_user = rng.choice(users)
    target_res = rng.choice(resources)

    # State:
    # memberships[user] = set of groups
    # direct_allow[user] = set of resources
    # group_allow[group] = set of resources
    # direct_deny[user] = set of resources
    # group_deny[group] = set of resources
    memberships: dict[str, set[str]] = {u: set() for u in users}
    direct_allow: dict[str, set[str]] = {u: set() for u in users}
    group_allow: dict[str, set[str]] = {g: set() for g in groups}
    direct_deny: dict[str, set[str]] = {u: set() for u in users}
    group_deny: dict[str, set[str]] = {g: set() for g in groups}

    n_events = rng.randint(36, 48) if hard else rng.randint(16, 22)
    noise_rate = 0.30 if hard else 0.18

    lines: list[str] = []
    op_log: list[tuple] = []
    ts_idx = 0

    def emit(ev: str, fields: str, prose: str) -> None:
        nonlocal ts_idx
        if rng.random() < noise_rate:
            lines.append(_noise_line(rng, _fmt_ts(ts_idx), ood))
            ts_idx += 1
        if ood:
            lines.append(f"[{_fmt_ts(ts_idx)}] IAM-AUDIT :: {prose}")
        else:
            lines.append(f"ts={_fmt_ts(ts_idx)} svc=iam event={ev} {fields}")
        ts_idx += 1

    # Seed initial memberships & grants
    for u in users:
        g = rng.choice(groups)
        memberships[u].add(g)
        emit("GROUP_ADD", f"user={u} group={g}", f"added user {u} to group {g}")
        op_log.append(("GROUP_ADD", u, g))

    for _ in range(n_events):
        action = rng.choices(
            ("GROUP_ADD", "GROUP_REM", "GRANT_USER", "REVOKE_USER", "GRANT_GROUP", "REVOKE_GROUP", "DENY_USER", "CLEAR_DENY_USER", "DENY_GROUP", "CLEAR_DENY_GROUP"),
            weights=(0.14, 0.11, 0.12, 0.10, 0.14, 0.11, 0.08, 0.06, 0.08, 0.06),
            k=1,
        )[0]
        u = target_user if rng.random() < 0.45 else rng.choice(users)
        g = rng.choice(groups)
        r = target_res if rng.random() < 0.45 else rng.choice(resources)

        if action == "GROUP_ADD":
            memberships[u].add(g)
            emit("GROUP_ADD", f"user={u} group={g}", f"added user {u} to group {g}")
            op_log.append((action, u, g))
        elif action == "GROUP_REM":
            memberships[u].discard(g)
            emit("GROUP_REM", f"user={u} group={g}", f"removed user {u} from group {g}")
            op_log.append((action, u, g))
        elif action == "GRANT_USER":
            direct_allow[u].add(r)
            emit("GRANT_USER", f"user={u} resource={r}", f"granted direct ALLOW on {r} to user {u}")
            op_log.append((action, u, r))
        elif action == "REVOKE_USER":
            direct_allow[u].discard(r)
            emit("REVOKE_USER", f"user={u} resource={r}", f"revoked direct ALLOW on {r} from user {u}")
            op_log.append((action, u, r))
        elif action == "GRANT_GROUP":
            group_allow[g].add(r)
            emit("GRANT_GROUP", f"group={g} resource={r}", f"granted group ALLOW on {r} to group {g}")
            op_log.append((action, g, r))
        elif action == "REVOKE_GROUP":
            group_allow[g].discard(r)
            emit("REVOKE_GROUP", f"group={g} resource={r}", f"revoked group ALLOW on {r} from group {g}")
            op_log.append((action, g, r))
        elif action == "DENY_USER":
            direct_deny[u].add(r)
            emit("DENY_USER", f"user={u} resource={r}", f"added explicit DENY on {r} for user {u}")
            op_log.append((action, u, r))
        elif action == "CLEAR_DENY_USER":
            direct_deny[u].discard(r)
            emit("CLEAR_DENY_USER", f"user={u} resource={r}", f"cleared explicit DENY on {r} for user {u}")
            op_log.append((action, u, r))
        elif action == "DENY_GROUP":
            group_deny[g].add(r)
            emit("DENY_GROUP", f"group={g} resource={r}", f"added explicit group DENY on {r} for group {g}")
            op_log.append((action, g, r))
        else:
            group_deny[g].discard(r)
            emit("CLEAR_DENY_GROUP", f"group={g} resource={r}", f"cleared explicit group DENY on {r} for group {g}")
            op_log.append((action, g, r))

    u_groups = sorted(memberships[target_user])
    has_direct_allow = target_res in direct_allow[target_user]
    allow_groups = [g for g in u_groups if target_res in group_allow[g]]
    has_direct_deny = target_res in direct_deny[target_user]
    deny_groups = [g for g in u_groups if target_res in group_deny[g]]

    explicit_deny = has_direct_deny or bool(deny_groups)
    explicit_allow = has_direct_allow or bool(allow_groups)
    ans = "ALLOW" if (explicit_allow and not explicit_deny) else "DENY"

    rel_trace: list[str] = []
    for entry in op_log:
        act = entry[0]
        if (
            (act in ("GROUP_ADD", "GROUP_REM") and entry[1] == target_user)
            or (act in ("GRANT_USER", "REVOKE_USER", "DENY_USER", "CLEAR_DENY_USER") and entry[1] == target_user and entry[2] == target_res)
            or (act in ("GRANT_GROUP", "REVOKE_GROUP", "DENY_GROUP", "CLEAR_DENY_GROUP") and entry[2] == target_res)
        ):
            rel_trace.append(f"{act} {entry[1]} {entry[2]}")

    trace = (
        f"Relevant events for {target_user}/{target_res}: {'; '.join(rel_trace) if rel_trace else 'none'}.\n"
        f"Final groups for {target_user}: {u_groups}.\n"
        f"On {target_res}: direct_allow={has_direct_allow}, allow_groups={allow_groups}; "
        f"direct_deny={has_direct_deny}, deny_groups={deny_groups}.\n"
        f"Explicit DENY overrides ALLOW; default is DENY -> verdict={ans}.\n"
        f"Final answer: {ans}"
    )

    prompt = (
        "You are auditing a chronological Cloud IAM / RBAC policy log. Rules:\n"
        "- Access starts with default DENY.\n"
        "- A user has ALLOW on a resource if they have an active direct ALLOW or belong to any group with an active group ALLOW.\n"
        "- Any active explicit DENY (direct on user OR on any group the user currently belongs to) overrides every ALLOW.\n"
        "- Leaving a group immediately removes inherited ALLOWs and DENYs from that group.\n\n"
        "Log:\n" + "\n".join(lines) + "\n\n"
        f"Question: At the end of the log, is user `{target_user}` allowed access to `{target_res}`? Answer ALLOW or DENY. Be concise.\n"
        "End your response with exactly one line: Final answer: <ALLOW or DENY>"
    )
    spec = {"target_user": target_user, "target_res": target_res, "ops": op_log, "ood": ood}
    return LogItem(
        item_id=f"rbac_audit_{'ood' if ood else 'id'}_{seed}",
        family="rbac_audit",
        seed=seed,
        ood=ood,
        log_format="syslog_prose" if ood else "kv_structured",
        prompt=prompt,
        answer=ans,
        trace=trace,
        spec_hash=_spec_hash("rbac_audit", spec),
        metadata={"n_lines": len(lines), "target_user": target_user, "target_res": target_res},
    )


# ---------------------------------------------------------------------------
# 3. INCIDENT_RCA: Microservice Cascade & Root-Cause Attribution
# ---------------------------------------------------------------------------
def generate_incident_rca(seed: int, ood: bool = False, *, long_id: bool = False) -> LogItem:
    hard = ood or long_id
    rng = random.Random(seed)
    all_svcs = ["edge-gw", "auth-svc", "order-api", "cart-svc", "inventory-db", "payment-svc", "cache-redis", "search-idx", "billing-db", "queue-bus"]
    n_svcs = 8 if hard else 6
    svcs = rng.sample(all_svcs, n_svcs)
    # Build a clean dependency chain for the outage + parallel distractor branches
    chain_len = rng.randint(4, 5) if hard else 3
    chain = svcs[:chain_len]  # chain[0] is user-facing symptom, chain[-1] is root cause!
    distractors = svcs[chain_len:]

    # Edges: caller -> callee (upstream dependency)
    edges = [(chain[i], chain[i + 1]) for i in range(chain_len - 1)]
    # Add extra distractor dependencies not leading to root cause
    for d in distractors:
        caller = rng.choice(chain[:-1])
        edges.append((caller, d))
    rng.shuffle(edges)

    root_svc = chain[-1]
    root_ev = f"EV-{rng.randint(100, 999)}"
    symptom_svc = chain[0]

    # Build chronological events: harmless deploys/recoveries + true fault at root_svc + cascade up to symptom_svc
    events: list[tuple[str, str, str]] = []
    # 1. Early harmless deploys/flips (some on distractors, some rolled back cleanly)
    n_decoy = rng.randint(12, 16) if hard else rng.randint(5, 8)
    used_evs = {root_ev}

    def next_ev() -> str:
        while True:
            eid = f"EV-{rng.randint(100, 999)}"
            if eid not in used_evs:
                used_evs.add(eid)
                return eid

    for _ in range(n_decoy // 2):
        s = rng.choice(svcs)
        eid = next_ev()
        if s == root_svc:
            events.append(("DEPLOY_OK", f"id={eid} svc={s} status=HEALTHY", f"deploy {eid} on {s} verified HEALTHY"))
        else:
            events.append(("CONFIG_ROLLOUT", f"id={eid} svc={s} status=HEALTHY", f"config change {eid} on {s} succeeded (HEALTHY)"))

    # 2. Inject ONE unrecovered fault on a distractor (red herring: NOT an ancestor of symptom's failing path, or recovered before alert!)
    rh_svc = distractors[0]
    rh_ev = next_ev()
    events.append(("FAULT_START", f"id={rh_ev} svc={rh_svc} err=TIMEOUT", f"fault {rh_ev} started on {rh_svc} (TIMEOUT)"))
    events.append(("FAULT_RECOVERED", f"id={rh_ev} svc={rh_svc} status=RESOLVED", f"fault {rh_ev} on {rh_svc} auto-resolved"))

    # 3. Inject TRUE unrecovered root fault on root_svc
    fault_kind = rng.choice(("BAD_CONFIG", "OOM_CRASH", "POOL_EXHAUSTED", "CERT_EXPIRED"))
    events.append(("FAULT_START", f"id={root_ev} svc={root_svc} err={fault_kind}", f"unrecovered fault {root_ev} triggered on {root_svc} ({fault_kind})"))

    # 4. Interleave noise + decoy faults on unrelated services + cascade chain root -> ... -> symptom
    cascade = []
    for i in range(chain_len - 2, -1, -1):
        caller, callee = chain[i], chain[i + 1]
        ceid = next_ev()
        cascade.append(("UPSTREAM_ERR", f"id={ceid} svc={caller} upstream={callee} err=503", f"{caller} reported 503 due to failing upstream {callee} ({ceid})"))

    for c_ev in cascade:
        for _ in range(rng.randint(3, 6) if hard else rng.randint(1, 3)):
            s = rng.choice(distractors)
            eid = next_ev()
            events.append(("WARN_RETRY", f"id={eid} svc={s} detail=transient_retry_ok", f"transient retry {eid} on {s} recovered immediately"))
        events.append(c_ev)

    # 5. Final page alert on symptom_svc
    alert_ev = next_ev()
    events.append(("PAGE_ALERT", f"id={alert_ev} svc={symptom_svc} status=OUTAGE", f"PAGE ALERT {alert_ev}: customer-facing outage on {symptom_svc}"))

    lines: list[str] = []
    ts_idx = 0
    noise_rate = 0.45 if hard else 0.25
    dep_str = ", ".join(f"{a}->{b}" for a, b in edges)
    if ood:
        lines.append(f"[{_fmt_ts(ts_idx)}] TOPOLOGY :: service call graph: {dep_str}")
    else:
        lines.append(f"ts={_fmt_ts(ts_idx)} svc=topo event=DEPS edges={dep_str}")
    ts_idx += 1

    for ev, fields, prose in events:
        if rng.random() < noise_rate:
            lines.append(_noise_line(rng, _fmt_ts(ts_idx), ood))
            ts_idx += 1
        if ood:
            lines.append(f"[{_fmt_ts(ts_idx)}] INCIDENT :: {prose}")
        else:
            lines.append(f"ts={_fmt_ts(ts_idx)} event={ev} {fields}")
        ts_idx += 1

    ans = f"{root_svc}/{root_ev}".upper()
    chain_trace = " -> ".join(chain)
    trace = (
        f"Outage paged on {symptom_svc}. Tracing UPSTREAM_ERR chain: {chain_trace}.\n"
        f"Earlier fault {rh_ev} on {rh_svc} was RESOLVED; transient retries recovered.\n"
        f"Deepest unrecovered FAULT_START in the failing upstream chain is {root_ev} on {root_svc} ({fault_kind}).\n"
        f"Final answer: {ans}"
    )

    prompt = (
        "You are an SRE diagnosing a production outage from a microservice incident log.\n"
        "Rules:\n"
        "- A PAGE_ALERT marks the customer-facing symptom service.\n"
        "- Follow UPSTREAM_ERR events backward along the failing dependency chain to find the deepest unrecovered FAULT_START.\n"
        "- Ignore deploys marked HEALTHY, transient retries, and faults that have a matching FAULT_RECOVERED/RESOLVED event.\n\n"
        "Log:\n" + "\n".join(lines) + "\n\n"
        "Question: Identify the root-cause service and fault event ID in the format `<service>/<event_id>` (case-insensitive, e.g., `payment-svc/EV-412`). Be concise.\n"
        "End your response with exactly one line: Final answer: <service>/<event_id>"
    )
    spec = {"chain": chain, "root_ev": root_ev, "fault": fault_kind, "edges": edges, "ood": ood}
    return LogItem(
        item_id=f"incident_rca_{'ood' if ood else 'id'}_{seed}",
        family="incident_rca",
        seed=seed,
        ood=ood,
        log_format="syslog_prose" if ood else "kv_structured",
        prompt=prompt,
        answer=ans,
        trace=trace,
        spec_hash=_spec_hash("incident_rca", spec),
        metadata={"n_lines": len(lines), "root": ans},
    )


# ---------------------------------------------------------------------------
# 4. FLAG_ROLLOUT: Feature-Flag & Canary Config Precedence Stream
# ---------------------------------------------------------------------------
def generate_flag_rollout(seed: int, ood: bool = False, *, long_id: bool = False) -> LogItem:
    hard = ood or long_id
    rng = random.Random(seed)
    flags = ["checkout_v2", "ranker_exp", "search_rerank", "video_hdr"][: (4 if hard else 3)]
    variants = ["CONTROL", "CANARY_A", "CANARY_B", "LEGACY", "FAST_PATH"]
    regions = ["us-east", "eu-west", "ap-south"]
    tiers = ["free", "pro", "enterprise"]
    users = ["u101", "u202", "u303", "u404"]

    target_flag = rng.choice(flags)
    target_user = rng.choice(users)
    user_region: dict[str, str] = {u: rng.choice(regions) for u in users}
    user_tier: dict[str, str] = {u: rng.choice(tiers) for u in users}

    # Precedence (highest to lowest):
    # 1. KILLSWITCH (forces CONTROL if active)
    # 2. USER_OVERRIDE[(flag, user)]
    # 3. REGION_RULE[(flag, region)]
    # 4. TIER_RULE[(flag, tier)]
    # 5. DEFAULT[flag]
    default_var: dict[str, str] = {f: "CONTROL" for f in flags}
    killswitch: dict[str, bool] = {f: False for f in flags}
    user_ovr: dict[tuple[str, str], str | None] = {}
    region_rule: dict[tuple[str, str], str | None] = {}
    tier_rule: dict[tuple[str, str], str | None] = {}

    n_events = rng.randint(36, 48) if hard else rng.randint(16, 22)
    noise_rate = 0.30 if hard else 0.18

    lines: list[str] = []
    op_log: list[tuple] = []
    ts_idx = 0

    def emit(ev: str, fields: str, prose: str) -> None:
        nonlocal ts_idx
        if rng.random() < noise_rate:
            lines.append(_noise_line(rng, _fmt_ts(ts_idx), ood))
            ts_idx += 1
        if ood:
            lines.append(f"[{_fmt_ts(ts_idx)}] FLAG-CFG :: {prose}")
        else:
            lines.append(f"ts={_fmt_ts(ts_idx)} svc=flagd event={ev} {fields}")
        ts_idx += 1

    # Emit initial user profiles
    for u in users:
        emit(
            "USER_PROFILE",
            f"user={u} region={user_region[u]} tier={user_tier[u]}",
            f"user {u} profile initialized: region={user_region[u]}, tier={user_tier[u]}",
        )
        op_log.append(("USER_PROFILE", u, user_region[u], user_tier[u]))

    for _ in range(n_events):
        action = rng.choices(
            ("SET_DEFAULT", "SET_TIER", "CLEAR_TIER", "SET_REGION", "CLEAR_REGION", "SET_USER_OVR", "CLEAR_USER_OVR", "KILL_ON", "KILL_OFF", "UPDATE_USER"),
            weights=(0.12, 0.14, 0.08, 0.14, 0.08, 0.12, 0.08, 0.07, 0.07, 0.10),
            k=1,
        )[0]
        f = target_flag if rng.random() < 0.50 else rng.choice(flags)
        u = target_user if rng.random() < 0.45 else rng.choice(users)
        r = rng.choice(regions)
        t = rng.choice(tiers)
        v = rng.choice(variants)

        if action == "SET_DEFAULT":
            default_var[f] = v
            emit("SET_DEFAULT", f"flag={f} variant={v}", f"default variant for {f} set to {v}")
            op_log.append((action, f, v))
        elif action == "SET_TIER":
            tier_rule[(f, t)] = v
            emit("SET_TIER", f"flag={f} tier={t} variant={v}", f"tier rule for {f} on tier={t} set to {v}")
            op_log.append((action, f, t, v))
        elif action == "CLEAR_TIER":
            tier_rule[(f, t)] = None
            emit("CLEAR_TIER", f"flag={f} tier={t}", f"cleared tier rule for {f} on tier={t}")
            op_log.append((action, f, t))
        elif action == "SET_REGION":
            region_rule[(f, r)] = v
            emit("SET_REGION", f"flag={f} region={r} variant={v}", f"region rule for {f} in {r} set to {v}")
            op_log.append((action, f, r, v))
        elif action == "CLEAR_REGION":
            region_rule[(f, r)] = None
            emit("CLEAR_REGION", f"flag={f} region={r}", f"cleared region rule for {f} in {r}")
            op_log.append((action, f, r))
        elif action == "SET_USER_OVR":
            user_ovr[(f, u)] = v
            emit("SET_USER_OVR", f"flag={f} user={u} variant={v}", f"direct user override for {f} on {u} set to {v}")
            op_log.append((action, f, u, v))
        elif action == "CLEAR_USER_OVR":
            user_ovr[(f, u)] = None
            emit("CLEAR_USER_OVR", f"flag={f} user={u}", f"cleared user override for {f} on {u}")
            op_log.append((action, f, u))
        elif action == "KILL_ON":
            killswitch[f] = True
            emit("KILL_ON", f"flag={f}", f"activated KILLSWITCH on {f} (forces CONTROL)")
            op_log.append((action, f))
        elif action == "KILL_OFF":
            killswitch[f] = False
            emit("KILL_OFF", f"flag={f}", f"deactivated KILLSWITCH on {f}")
            op_log.append((action, f))
        else:
            nr, nt = rng.choice(regions), rng.choice(tiers)
            user_region[u] = nr
            user_tier[u] = nt
            emit("UPDATE_USER", f"user={u} region={nr} tier={nt}", f"updated {u} profile -> region={nr}, tier={nt}")
            op_log.append((action, u, nr, nt))

    # Resolve precedence for (target_flag, target_user)
    ur = user_region[target_user]
    ut = user_tier[target_user]
    ks = killswitch[target_flag]
    uo = user_ovr.get((target_flag, target_user))
    rr = region_rule.get((target_flag, ur))
    tr = tier_rule.get((target_flag, ut))
    df = default_var[target_flag]

    if ks:
        ans, why = "CONTROL", "KILLSWITCH active"
    elif uo is not None:
        ans, why = uo, f"USER_OVR={uo}"
    elif rr is not None:
        ans, why = rr, f"REGION_RULE({ur})={rr}"
    elif tr is not None:
        ans, why = tr, f"TIER_RULE({ut})={tr}"
    else:
        ans, why = df, f"DEFAULT={df}"

    rel_flag: list[str] = []
    for entry in op_log:
        act = entry[0]
        if act in ("USER_PROFILE", "UPDATE_USER") and entry[1] == target_user:
            rel_flag.append(f"{act} {entry[1]}({entry[2]},{entry[3]})")
        elif (
            (act in ("KILL_ON", "KILL_OFF", "SET_DEFAULT", "SET_REGION", "CLEAR_REGION", "SET_TIER", "CLEAR_TIER") and entry[1] == target_flag)
            or (act in ("SET_USER_OVR", "CLEAR_USER_OVR") and entry[1] == target_flag and entry[2] == target_user)
        ):
            rel_flag.append(" ".join(str(x) for x in entry))

    trace = (
        f"Relevant events for {target_flag}/{target_user}: {'; '.join(rel_flag) if rel_flag else 'none'}.\n"
        f"User {target_user} final profile: region={ur}, tier={ut}.\n"
        f"For flag {target_flag}: killswitch={ks}, user_ovr={uo}, region_rule({ur})={rr}, tier_rule({ut})={tr}, default={df}.\n"
        f"Highest-precedence active rule: {why} -> {ans}.\n"
        f"Final answer: {ans}"
    )

    prompt = (
        "You are auditing a chronological feature-flag configuration log. Precedence (highest to lowest):\n"
        "1. KILLSWITCH active (KILL_ON without later KILL_OFF) -> forces CONTROL.\n"
        "2. Active user override (SET_USER_OVR not cleared by CLEAR_USER_OVR).\n"
        "3. Active region rule for the user's current region (SET_REGION not cleared).\n"
        "4. Active tier rule for the user's current tier (SET_TIER not cleared).\n"
        "5. Flag default (starts at CONTROL, updated by SET_DEFAULT).\n\n"
        "Log:\n" + "\n".join(lines) + "\n\n"
        f"Question: At the end of the log, what variant of flag `{target_flag}` is served to user `{target_user}`? Be concise.\n"
        "End your response with exactly one line: Final answer: <VARIANT>"
    )
    spec = {"target_flag": target_flag, "target_user": target_user, "ops": op_log, "ood": ood}
    return LogItem(
        item_id=f"flag_rollout_{'ood' if ood else 'id'}_{seed}",
        family="flag_rollout",
        seed=seed,
        ood=ood,
        log_format="syslog_prose" if ood else "kv_structured",
        prompt=prompt,
        answer=ans,
        trace=trace,
        spec_hash=_spec_hash("flag_rollout", spec),
        metadata={"n_lines": len(lines), "target_flag": target_flag, "target_user": target_user},
    )


_GEN_MAP = {
    "kv_tx": generate_kv_tx,
    "rbac_audit": generate_rbac_audit,
    "incident_rca": generate_incident_rca,
    "flag_rollout": generate_flag_rollout,
}


def generate_item(family: str, seed: int, *, ood: bool = False, long_id: bool = False) -> LogItem:
    return _GEN_MAP[family](seed, ood=ood, long_id=long_id)
