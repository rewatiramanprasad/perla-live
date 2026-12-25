"""Real HTTP integration & security tests for Orchestrator Live Workers Dashboard API & UI."""

from __future__ import annotations

import http.client
import json
import socket
from pathlib import Path
from typing import Any

import pytest

from perla.config import load_config
from perla.web.dashboard import DashboardPaths, DashboardServer


class _FakeWorkerPool:
    """Lightweight duck-typed worker pool implementing the dashboard pool protocol."""

    def __init__(self, *, max_concurrent: int = 3) -> None:
        self.max_concurrent = max_concurrent
        self.tasks: list[dict[str, Any]] = [
            {
                "task_id": 1,
                "title": "Run pytest suite",
                "kind": "coding",
                "worker_type": "claude",
                "status": "running",
                "elapsed_seconds": 12.4,
                "progress": "Running 42/80 tests",
                "summary": "",
                "error": "",
            },
            {
                "task_id": 2,
                "title": "Research RAG benchmarks",
                "kind": "research",
                "worker_type": "brain",
                "status": "queued",
                "elapsed_seconds": 1.2,
                "progress": "Waiting for worker slot",
                "summary": "",
                "error": "",
            },
            {
                "task_id": 3,
                "title": "Sync notes",
                "kind": "utility",
                "worker_type": "local",
                "status": "completed",
                "elapsed_seconds": 4.8,
                "progress": "",
                "summary": "Synced 5 files cleanly",
                "error": "",
            },
        ]
        self.cancelled_ids: list[int] = []

    def _active_count(self) -> int:
        return sum(1 for t in self.tasks if t["status"] in ("running", "queued"))

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "active_count": self._active_count(),
            "max_concurrent": self.max_concurrent,
            "tasks": [dict(t) for t in self.tasks],
        }

    def cancel(self, task_id: int) -> bool:
        for t in self.tasks:
            if t["task_id"] == task_id and t["status"] in ("running", "queued"):
                t["status"] = "cancelled"
                t["progress"] = "Cancelled by user"
                self.cancelled_ids.append(task_id)
                return True
        return False

    def cancel_all(self) -> int:
        count = 0
        for t in self.tasks:
            if t["status"] in ("running", "queued"):
                t["status"] = "cancelled"
                t["progress"] = "Cancelled by user"
                self.cancelled_ids.append(t["task_id"])
                count += 1
        return count


def _http_req(
    server: DashboardServer,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    csrf: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str, dict[str, str]]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    hdrs: dict[str, str] = {}
    if headers:
        hdrs.update(headers)
    if csrf is not None:
        hdrs["X-Perla-CSRF"] = csrf
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, raw, resp_headers


def _read_first_heartbeat(server: DashboardServer) -> dict[str, Any]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    conn.request("GET", "/api/events")
    resp = conn.getresponse()
    assert resp.status == 200
    line1 = resp.readline().decode("utf-8")
    line2 = resp.readline().decode("utf-8")
    conn.close()
    assert line1.strip() == "event: heartbeat"
    assert line2.startswith("data: ")
    return json.loads(line2[len("data: ") :])


@pytest.fixture()
def make_dashboard(tmp_path: Path):
    servers: list[DashboardServer] = []

    def _factory(*, worker_pool: Any = None) -> DashboardServer:
        cfg_path = tmp_path / "config.yaml"
        if not cfg_path.exists():
            cfg_path.write_text(
                "ui:\n  enabled: false\n"
                "gateway:\n  active_backend: agy\n"
                "dashboard:\n  enabled: true\n  port: 7788\n",
                encoding="utf-8",
            )
        cfg = load_config(cfg_path)
        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
        )
        paths.meetings_dir.mkdir(parents=True, exist_ok=True)
        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
            heartbeat_interval_s=0.25,
            worker_pool=worker_pool,
        )
        server.start(background=True)
        servers.append(server)
        return server

    yield _factory

    for srv in servers:
        srv.stop()


class TestDashboardWorkersAPI:
    def test_get_workers_without_pool_and_dynamic_attach_detach(self, make_dashboard):
        server = make_dashboard(worker_pool=None)

        st, raw, _ = _http_req(server, "GET", "/api/workers")
        assert st == 200
        data = json.loads(raw)
        assert data == {
            "available": False,
            "active_count": 0,
            "max_concurrent": 0,
            "tasks": [],
        }

        hb0 = _read_first_heartbeat(server)
        assert hb0["workers_active"] == 0

        # Valid cancel requests return 503 when no pool is attached
        st_c1, _, _ = _http_req(
            server,
            "POST",
            "/api/workers/1/cancel",
            body={},
            csrf=server.csrf_token,
        )
        assert st_c1 == 503

        st_c2, _, _ = _http_req(
            server,
            "POST",
            "/api/workers/cancel-all",
            body={},
            csrf=server.csrf_token,
        )
        assert st_c2 == 503

        # Dynamically attach worker pool via set_worker_pool()
        pool = _FakeWorkerPool(max_concurrent=4)
        server.set_worker_pool(pool)

        st2, raw2, _ = _http_req(server, "GET", "/api/workers")
        assert st2 == 200
        data2 = json.loads(raw2)
        assert data2["available"] is True
        assert data2["active_count"] == 2
        assert data2["max_concurrent"] == 4
        assert len(data2["tasks"]) == 3
        assert data2["tasks"][0]["title"] == "Run pytest suite"

        hb1 = _read_first_heartbeat(server)
        assert hb1["workers_active"] == 2

        # Dynamically detach worker pool
        server.set_worker_pool(None)
        st3, raw3, _ = _http_req(server, "GET", "/api/workers")
        assert st3 == 200
        assert json.loads(raw3)["available"] is False

    def test_get_workers_redacts_secrets_defensively(self, make_dashboard):
        pool = _FakeWorkerPool()
        pool.tasks[0]["progress"] = "Using GROQ_API_KEY=gsk_supersecretleak123456789012345"
        pool.tasks[0]["summary"] = "Token sk-proj-abcdefghijklmnopqrstuvwxyz123456"
        pool.tasks[0]["prompt"] = "raw user prompt that must never leak"
        server = make_dashboard(worker_pool=pool)

        st, raw, _ = _http_req(server, "GET", "/api/workers")
        assert st == 200
        assert "gsk_supersecretleak123456789012345" not in raw
        assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in raw
        assert "raw user prompt that must never leak" not in raw
        data = json.loads(raw)
        assert all("prompt" not in t for t in data["tasks"])

    def test_cancel_endpoints_csrf_origin_validation_and_bad_ids(self, make_dashboard):
        pool = _FakeWorkerPool()
        server = make_dashboard(worker_pool=pool)

        # Missing CSRF -> 403 on all cancel endpoints
        for route, payload in (
            ("/api/workers/1/cancel", {}),
            ("/api/workers/cancel", {"task_id": 1}),
            ("/api/workers/cancel-all", {}),
        ):
            st_no_csrf, raw_no_csrf, _ = _http_req(server, "POST", route, body=payload)
            assert st_no_csrf == 403
            assert "csrf" in raw_no_csrf.lower()

        # Cross-origin request with valid CSRF -> 403
        st_origin, raw_origin, _ = _http_req(
            server,
            "POST",
            "/api/workers/1/cancel",
            body={},
            csrf=server.csrf_token,
            headers={"Origin": "https://evil.example.com"},
        )
        assert st_origin == 403
        assert "origin" in raw_origin.lower()

        # Invalid non-localhost Host -> 403
        st_host, _, _ = _http_req(
            server,
            "GET",
            "/api/workers",
            headers={"Host": "evil.attacker.test:7788"},
        )
        assert st_host == 403

        # Invalid non-integer / non-positive / non-ASCII digit task IDs in path -> 400
        for bad_route in (
            "/api/workers/abc/cancel",
            "/api/workers/0/cancel",
            "/api/workers/-5/cancel",
            "/api/workers/1.5/cancel",
            "/api/workers/%C2%B2/cancel",
        ):
            st_bad, _, _ = _http_req(server, "POST", bad_route, body={}, csrf=server.csrf_token)
            assert st_bad == 400, f"Expected 400 for {bad_route}, got {st_bad}"

        # Raw latin-1 superscript '²' (0xb2) in request line -> must return 400, not 500
        with socket.create_connection((server.host, server.port), timeout=5) as sock:
            raw_req = (
                b"POST /api/workers/\xb2/cancel HTTP/1.1\r\n"
                + f"Host: {server.host}:{server.port}\r\n".encode("ascii")
                + f"X-Perla-CSRF: {server.csrf_token}\r\n".encode("ascii")
                + b"Content-Type: application/json\r\n"
                + b"Content-Length: 2\r\n"
                + b"Connection: close\r\n\r\n{}"
            )
            sock.sendall(raw_req)
            resp_bytes = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                resp_bytes += chunk
        status_line = resp_bytes.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        assert " 400 " in status_line, f"Expected 400 for raw non-ASCII digit, got {status_line!r}"

        # Invalid task_id in JSON body -> 400
        for bad_body in (
            {},
            {"task_id": "abc"},
            {"task_id": "1"},
            {"task_id": True},
            {"task_id": 0},
            {"task_id": -2},
        ):
            st_bad_body, _, _ = _http_req(
                server,
                "POST",
                "/api/workers/cancel",
                body=bad_body,
                csrf=server.csrf_token,
            )
            assert st_bad_body == 400, f"Expected 400 for {bad_body}, got {st_bad_body}"

        # Valid cancel via path route -> 200
        st_ok1, raw_ok1, _ = _http_req(
            server,
            "POST",
            "/api/workers/1/cancel",
            body={},
            csrf=server.csrf_token,
        )
        assert st_ok1 == 200
        assert json.loads(raw_ok1) == {"ok": True, "cancelled": True, "task_id": 1}

        # Cancelling already-completed task -> 200 with cancelled=False
        st_done, raw_done, _ = _http_req(
            server,
            "POST",
            "/api/workers/cancel",
            body={"task_id": 3},
            csrf=server.csrf_token,
        )
        assert st_done == 200
        assert json.loads(raw_done) == {"ok": True, "cancelled": False, "task_id": 3}

        # Heartbeat reflects updated active_count (1 remaining)
        hb_mid = _read_first_heartbeat(server)
        assert hb_mid["workers_active"] == 1

        # Cancel all remaining active tasks -> 200 with cancelled_count=1
        st_all, raw_all, _ = _http_req(
            server,
            "POST",
            "/api/workers/cancel-all",
            body={},
            csrf=server.csrf_token,
        )
        assert st_all == 200
        assert json.loads(raw_all) == {"ok": True, "cancelled_count": 1}
        assert pool.cancelled_ids == [1, 2]

        hb_end = _read_first_heartbeat(server)
        assert hb_end["workers_active"] == 0


class TestDashboardWorkersUI:
    def test_ui_html_serves_live_workers_controls_and_stays_offline_xss_safe(self, make_dashboard):
        server = make_dashboard(worker_pool=_FakeWorkerPool())

        st, html_text, headers = _http_req(server, "GET", "/")
        assert st == 200
        assert "text/html" in headers.get("content-type", "")
        # Still 100% offline
        assert "https://" not in html_text
        assert "http://" not in html_text

        # Live Workers UI controls & API wiring
        assert 'id="live-workers-card"' in html_text
        assert 'id="workers-active-badge"' in html_text
        assert 'id="workers-list"' in html_text
        assert 'id="workers-cancel-all-btn"' in html_text
        assert "api('/api/workers')" in html_text
        assert "/api/workers/cancel-all" in html_text
        assert "workers_active" in html_text
        assert "count + ' active'" in html_text
        assert "count + ' running'" not in html_text

        # Verify renderWorkersList uses safe DOM creation and never innerHTML
        start_idx = html_text.index("function renderWorkersList(")
        end_idx = html_text.index("async function loadWorkers(")
        render_fn_src = html_text[start_idx:end_idx]
        assert "innerHTML" not in render_fn_src
        assert "document.createElement" in render_fn_src
        assert ".textContent" in render_fn_src
