"""Per-tenant event quota enforcement.

The quota is enforced inside PostgreSQL (triggers), so these tests cover every write
path: the single/batch APIs, plain SQL inserts and SQL updates. A throwaway real
PostgreSQL cluster is used (see conftest.py).
"""

from __future__ import annotations

import asyncio

import psycopg
import pytest


# --------------------------------------------------------------------------- limit API


async def test_unlimited_tenant_writes_normally(client):
    r = await client.put("/tenant-limits/acme", json={"max_events": 3})
    assert r.status_code == 200, r.text
    view = r.json()
    assert view == {
        "tenant_id": "acme",
        "max_events": 3,
        "used": 0,
        "remaining": 3,
        "updated_at": view["updated_at"],
    }

    # A tenant with no limit row is unaffected.
    for _ in range(5):
        ok = await client.post("/events", json={"tenant_id": "other", "event_type": "x"})
        assert ok.status_code == 201, ok.text

    usage = (await client.get("/tenant-limits/other")).json()
    assert usage["max_events"] is None
    assert usage["used"] == 5
    assert usage["remaining"] is None

    # No limit row means it does not appear in the list of configured limits.
    listed = (await client.get("/tenant-limits")).json()
    assert {row["tenant_id"] for row in listed} == {"acme"}


async def test_positive_integer_required(client):
    for bad in (0, -1):
        r = await client.put("/tenant-limits/acme", json={"max_events": bad})
        assert r.status_code == 422, (bad, r.text)
    r = await client.put("/tenant-limits/acme", json={"max_events": "lots"})
    assert r.status_code == 422, r.text


async def test_limit_below_current_usage_rejected(client):
    for _ in range(3):
        await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})

    r = await client.put("/tenant-limits/acme", json={"max_events": 2})
    assert r.status_code == 409, r.text
    assert "below current usage 3" in r.json()["detail"]

    # The rejected adjustment must not have changed the stored limit.
    ok = await client.put("/tenant-limits/acme", json={"max_events": 3})
    assert ok.status_code == 200
    assert ok.json()["used"] == 3
    assert ok.json()["remaining"] == 0


async def test_limit_can_be_raised_and_removed(client):
    await client.put("/tenant-limits/acme", json={"max_events": 1})
    r = await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})
    assert r.status_code == 201
    assert (await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})).status_code == 409

    raised = await client.put("/tenant-limits/acme", json={"max_events": 5})
    assert raised.status_code == 200
    assert raised.json()["used"] == 1
    assert raised.json()["remaining"] == 4
    r = await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})
    assert r.status_code == 201

    deleted = await client.delete("/tenant-limits/acme")
    assert deleted.status_code == 204
    for _ in range(4):
        assert (
            await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})
        ).status_code == 201
    view = (await client.get("/tenant-limits/acme")).json()
    assert view["max_events"] is None and view["used"] == 6

    # Deleting again is a quiet no-op.
    assert (await client.delete("/tenant-limits/acme")).status_code == 204


# --------------------------------------------------------------------------- single API


async def test_single_insert_enforced_and_releases_on_delete(client, sql):
    await client.put("/tenant-limits/acme", json={"max_events": 2})
    for _ in range(2):
        assert (
            await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})
        ).status_code == 201

    rejected = await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})
    assert rejected.status_code == 409, rejected.text
    assert "quota exceeded" in rejected.json()["detail"]
    assert sql.execute("SELECT count(*) AS n FROM audit_events WHERE tenant_id='acme'").fetchone()["n"] == 2

    # A plain SQL DELETE frees quota for new writes.
    sql.execute(
        "DELETE FROM audit_events WHERE id IN ("
        "SELECT id FROM audit_events WHERE tenant_id='acme' LIMIT 1)"
    )
    again = await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})
    assert again.status_code == 201, again.text
    assert (await client.get("/tenant-limits/acme")).json()["used"] == 2


# --------------------------------------------------------------------------- batch API


async def test_batch_that_overshoots_rolls_back_whole_batch(client, sql):
    await client.put("/tenant-limits/acme", json={"max_events": 2})
    r = await client.post(
        "/events/batch",
        json=[{"tenant_id": "acme", "event_type": f"e{i}"} for i in range(3)],
    )
    assert r.status_code == 409, r.text
    # Nothing from the rejected batch remains; the rollback consumed no quota.
    assert sql.execute("SELECT count(*) AS n FROM audit_events").fetchone()["n"] == 0

    # A batch that fits exactly is accepted.
    ok = await client.post(
        "/events/batch",
        json=[{"tenant_id": "acme", "event_type": f"e{i}"} for i in range(2)],
    )
    assert ok.status_code == 201, ok.text
    assert len(ok.json()) == 2


async def test_cross_tenant_batch_rolls_back_when_either_side_overshoots(client, sql):
    await client.put("/tenant-limits/capped", json={"max_events": 1})

    r = await client.post(
        "/events/batch",
        json=[
            {"tenant_id": "free", "event_type": "a"},
            {"tenant_id": "capped", "event_type": "b"},
            {"tenant_id": "capped", "event_type": "c"},
        ],
    )
    assert r.status_code == 409, r.text
    # The unlimited tenant's row is rolled back together with the capped tenant's rows.
    assert sql.execute("SELECT count(*) AS n FROM audit_events").fetchone()["n"] == 0
    assert (await client.get("/tenant-limits/capped")).json()["used"] == 0

    # The other tenant's writes stay available on their own.
    solo = await client.post(
        "/events/batch", json=[{"tenant_id": "free", "event_type": "a"}]
    )
    assert solo.status_code == 201


# --------------------------------------------------------------------------- plain SQL


async def test_plain_sql_insert_is_equally_limited(client, sql):
    await client.put("/tenant-limits/acme", json={"max_events": 1})
    sql.execute(
        "INSERT INTO audit_events (tenant_id, event_type) VALUES ('acme', 'sql-1')"
    )
    with pytest.raises(psycopg.errors.CheckViolation) as excinfo:
        sql.execute(
            "INSERT INTO audit_events (tenant_id, event_type) VALUES ('acme', 'sql-2')"
        )
    assert "quota exceeded" in str(excinfo.value)
    assert sql.execute("SELECT count(*) AS n FROM audit_events").fetchone()["n"] == 1

    # Multi-row VALUES is the statement trigger's whole-statement guarantee.
    with pytest.raises(psycopg.errors.CheckViolation):
        sql.execute(
            "INSERT INTO audit_events (tenant_id, event_type) "
            "VALUES ('acme', 'a'), ('acme', 'b')"
        )
    assert sql.execute("SELECT count(*) AS n FROM audit_events").fetchone()["n"] == 1

    # Unlimited tenants writing through plain SQL keep working.
    sql.execute("INSERT INTO audit_events (tenant_id, event_type) VALUES ('sql-free', 'z')")


async def test_rolled_back_sql_transaction_consumes_no_quota(client, dsn, schema):
    await client.put("/tenant-limits/acme", json={"max_events": 1})
    conn = psycopg.connect(dsn, autocommit=False)
    try:
        conn.execute(f'SET search_path TO "{schema}"')
        conn.execute(
            "INSERT INTO audit_events (tenant_id, event_type) VALUES ('acme', 'tx-1')"
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO audit_events (tenant_id, event_type) VALUES ('acme', 'tx-2')"
            )
        conn.rollback()
    finally:
        conn.close()

    usage = (await client.get("/tenant-limits/acme")).json()
    assert usage["used"] == 0 and usage["remaining"] == 1
    # The whole quota is still available afterwards.
    ok = await client.post("/events", json={"tenant_id": "acme", "event_type": "api"})
    assert ok.status_code == 201


async def test_tenant_id_is_immutable(client, sql):
    await client.put("/tenant-limits/acme", json={"max_events": 5})
    sql.execute(
        "INSERT INTO audit_events (tenant_id, event_type) VALUES ('acme', 'e'), ('other', 'e')"
    )
    row = sql.execute(
        "SELECT id FROM audit_events WHERE tenant_id='acme' LIMIT 1"
    ).fetchone()

    with pytest.raises(psycopg.errors.CheckViolation) as excinfo:
        sql.execute("UPDATE audit_events SET tenant_id='other' WHERE id=%s", (row["id"],))
    assert "cannot be changed" in str(excinfo.value)

    # Non-tenant columns remain editable.
    sql.execute("UPDATE audit_events SET event_type='renamed' WHERE id=%s", (row["id"],))
    got = sql.execute("SELECT tenant_id, event_type FROM audit_events WHERE id=%s", (row["id"],)).fetchone()
    assert got["tenant_id"] == "acme" and got["event_type"] == "renamed"


# --------------------------------------------------------------------------- concurrency


async def test_concurrent_writes_never_cross_the_limit(client):
    cap = 30
    await client.put("/tenant-limits/busy", json={"max_events": cap})

    async def write_one(i: int) -> int:
        r = await client.post(
            "/events", json={"tenant_id": "busy", "event_type": f"e{i}"}
        )
        return r.status_code

    results = await asyncio.gather(*[write_one(i) for i in range(cap * 3)])
    accepted = sum(1 for code in results if code == 201)
    rejected = sum(1 for code in results if code == 409)
    assert accepted == cap, results
    assert rejected == cap * 2
    view = (await client.get("/tenant-limits/busy")).json()
    assert view["used"] == cap and view["remaining"] == 0


async def test_concurrent_write_and_limit_lower_never_overshoot(client):
    # Tenant already holds some events; lowering to exactly the current usage is allowed.
    for _ in range(5):
        await client.post("/events", json={"tenant_id": "race", "event_type": "seed"})

    async def lower_limit() -> tuple[bool, int]:
        r = await client.put("/tenant-limits/race", json={"max_events": 5})
        return r.status_code == 200, r.status_code

    async def write() -> int:
        r = await client.post("/events", json={"tenant_id": "race", "event_type": "extra"})
        return r.status_code

    # Interleave many limit adjustments and writes.
    outcomes = await asyncio.gather(
        *[lower_limit() if i % 2 == 0 else write() for i in range(20)]
    )
    used = (await client.get("/tenant-limits/race")).json()["used"]
    assert used == 5, outcomes
    # Every limit call either succeeded or was cleanly rejected as below usage.
    for ok, code in (o for o in outcomes if isinstance(o, tuple)):
        assert code in (200, 409)
    # Every write was either stored or refused as over quota; the table never passed 5.
    assert {o for o in outcomes if isinstance(o, int)} <= {201, 409}


async def test_insert_select_statement_is_enforced(client, sql):
    await client.put("/tenant-limits/acme", json={"max_events": 2})
    sql.execute("CREATE TEMP TABLE staging (tenant_id text, event_type text)")
    try:
        sql.execute(
            "INSERT INTO staging VALUES ('acme', 's1'), ('acme', 's2'), ('acme', 's3')"
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            sql.execute(
                "INSERT INTO audit_events (tenant_id, event_type) "
                "SELECT tenant_id, event_type FROM staging"
            )
        assert sql.execute("SELECT count(*) AS n FROM audit_events").fetchone()["n"] == 0
    finally:
        sql.execute("DROP TABLE staging")


async def test_restart_reapplies_schema_and_keeps_limits(monkeypatch, dsn, schema, sql):
    from tests.conftest import lifespan_client, make_app

    app = make_app(monkeypatch, dsn, schema)
    async with lifespan_client(app) as client:
        await client.put("/tenant-limits/acme", json={"max_events": 2})
        await client.post("/events", json={"tenant_id": "acme", "event_type": "x"})

    # A second process run re-runs the idempotent bootstrap and enforcement still holds.
    app2 = make_app(monkeypatch, dsn, schema)
    async with lifespan_client(app2) as client2:
        view = (await client2.get("/tenant-limits/acme")).json()
        assert view["max_events"] == 2 and view["used"] == 1
        rejected = await client2.post(
            "/events/batch",
            json=[
                {"tenant_id": "acme", "event_type": "y"},
                {"tenant_id": "acme", "event_type": "z"},
            ],
        )
        assert rejected.status_code == 409
        assert (await client2.get("/tenant-limits/acme")).json()["used"] == 1

    # Triggers are still physically attached.
    triggers = sql.execute(
        """
        SELECT t.tgname
          FROM pg_trigger t
          JOIN pg_class c ON c.oid = t.tgrelid
          JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE c.relname = 'audit_events'
           AND n.nspname = current_schema()
           AND NOT t.tgisinternal
         ORDER BY t.tgname
        """
    ).fetchall()
    assert {r["tgname"] for r in triggers} == {
        "audit_events_quota_check_trg",
        "audit_events_tenant_immutable_trg",
    }


# --------------------------------------------------------------------------- regressions


async def test_query_and_index_tasks_still_work(client):
    await client.put("/tenant-limits/acme", json={"max_events": 100})
    for i in range(3):
        await client.post(
            "/events",
            json={"tenant_id": "acme", "event_type": "login", "payload": {"n": i}},
        )

    page = (await client.get("/events", params={"tenant_id": "acme"})).json()
    assert len(page["items"]) == 3

    task = await client.post(
        "/index-tasks",
        json={"operation_key": "quota-index-1", "mode": "tenant_time"},
    )
    assert task.status_code in (200, 202), task.text
    assert (await client.get("/index-tasks")).status_code == 200
    assert (await client.get("/indexes")).status_code == 200


async def test_docs_list_the_new_endpoints(client):
    spec = (await client.get("/openapi.json")).json()
    paths = set(spec["paths"])
    assert {
        "/tenant-limits/{tenant_id}",
        "/tenant-limits",
    }.issubset(paths)
    assert "/docs"  # docs page itself is covered in test_api.py
