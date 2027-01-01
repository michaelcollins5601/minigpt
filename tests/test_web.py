"""Chat contract checks against disposable SQLite files."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager

import httpx
import pytest

from web import demo
from web.main import create_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "storage" / "test.db"
    monkeypatch.setenv("MINIGPT_DB_PATH", str(path))
    return path


@asynccontextmanager
async def running():
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.fixture
async def client(database):
    async with running() as api:
        yield api


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines()]


async def test_first_run_and_restart(database):
    async with running() as client:
        chats = (await client.get("/api/conversations")).json()
        assert [c["title"] for c in chats] == [ex[0] for ex in demo.EXAMPLES]
        assert chats[0]["updated_at"] > chats[-1]["updated_at"]
        for item in chats:
            assert (await client.delete(f"/api/conversations/{item['id']}")).status_code == 204
    async with running() as client:
        assert (await client.get("/api/conversations")).json() == []
        with sqlite3.connect(database) as db:
            assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 0


async def test_create_follow_up_and_rename(client, monkeypatch):
    async def fast_reply(history, stop, previous):
        answer = demo.reply(history)
        yield answer[:3]
        yield answer[3:]

    monkeypatch.setattr(demo, "generate", fast_reply)
    prompt = "  A moon\n  story 🌙  "
    first = events(await client.post("/api/chat", json={"content": prompt}))
    assert [item["type"] for item in first] == ["start", "delta", "delta", "done"]
    assert first[-1]["status"] == "complete"
    assert first[1]["text"] + first[2]["text"] == demo.MOON
    chat = first[0]["conversation"]
    assert chat["title"] == "A moon story 🌙"
    assert (await client.get("/api/conversations")).json()[0]["id"] == chat["id"]
    url = f"/api/conversations/{chat['id']}"
    rename = await client.patch(url, json={"title": "  Night  "})
    assert rename.json()["title"] == "Night"
    result = events(await client.post(
        "/api/chat", json={"conversation_id": chat["id"], "content": "What would you call it?"}
    ))
    assert result[0]["conversation"]["title"] == "Night"
    messages = (await client.get(url)).json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 2
    assert messages[0]["content"] == prompt.strip()
    assert messages[-1]["content"] == "Borrowed Light"
    assert all(m["status"] == "complete" for m in messages)
    assert demo.reply(["What would you call it?"]) != "Borrowed Light"


@pytest.mark.parametrize("disconnect", [False, True])
async def test_stop_and_release(client, monkeypatch, disconnect):
    ready = asyncio.Event()

    async def delayed(history, stop, previous):
        yield "A partial reply"
        ready.set()
        await asyncio.wait_for(stop.wait(), timeout=2)

    monkeypatch.setattr(demo, "generate", delayed)
    url = "/api/conversations/1"
    body = {"conversation_id": 1, "content": "hello"}
    pending = asyncio.create_task(client.post("/api/chat", json=body))
    await asyncio.wait_for(ready.wait(), timeout=2)
    assert (await client.post("/api/chat", json=body)).status_code == 409
    assert (await client.delete(url)).status_code == 409
    if disconnect:
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        assert (await client.post(url + "/stop")).status_code == 204
        assert events(await pending)[-1] == {"type": "done", "status": "stopped"}
    messages = (await client.get(url)).json()["messages"]
    assert messages[-1]["status"] == "stopped"
    assert messages[-1]["content"] == "A partial reply"
    assert (await client.delete(url)).status_code == 204


async def test_validation_and_missing_conversations(client):
    for prompt in ("  ", "a" * 4001):
        assert (await client.post("/api/chat", json={"content": prompt})).status_code == 422
    for title in (" ", "a" * 81):
        assert (await client.patch("/api/conversations/1", json={"title": title})).status_code == 422
    url = "/api/conversations/99"
    assert (await client.get(url)).status_code == 404
    assert (await client.patch(url, json={"title": "Hi"})).status_code == 404
    assert (await client.delete(url)).status_code == 404
    body = {"conversation_id": 99, "content": "Hello"}
    assert (await client.post("/api/chat", json=body)).status_code == 404
    assert len((await client.get("/api/conversations")).json()) == 5


async def test_real_demo_stream(client):
    result = events(await client.post("/api/chat", json={"content": "hello"}))
    pieces = [item["text"] for item in result if item["type"] == "delta"]
    assert len(pieces) > 1
    assert "".join(pieces) == demo.reply(["hello"])


async def test_reply_error_preserves_partial_output(client, monkeypatch):
    async def interrupted(history, stop, previous):
        yield "Just the first"
        raise RuntimeError("Synthetic generation failure")

    monkeypatch.setattr(demo, "generate", interrupted)
    output = events(await client.post("/api/chat", json={"content": "Hi"}))
    assert output[-1]["type"] == "error"
    chat_id = output[0]["conversation"]["id"]
    url = f"/api/conversations/{chat_id}"
    message = (await client.get(url)).json()["messages"][-1]
    assert message["status"] == "stopped"
    assert message["content"] == "Just the first"
    assert (await client.delete(url)).status_code == 204


async def test_server_only_exposes_static_directory(client):
    for path in ("/storage/minigpt.db", "/main.py", "/../database.py", "/.git/config"):
        assert (await client.get(path)).status_code == 404


async def test_chat_page_and_api_share_one_origin(client):
    page = await client.get("/")
    assert page.status_code == 200
    assert '<title>MiniGPT</title>' in page.text
    for path in ("/style.css", "/theme.js", "/app.js", "/api.js", "/messages.js", "/mark.svg"):
        asset = await client.get(path)
        assert asset.status_code == 200
        assert asset.content and "text/html" not in asset.headers["content-type"]
    assert (await client.get("/api/conversations")).json()[0]["title"] == demo.EXAMPLES[0][0]


async def test_migrate_pin_and_search(database):
    from web.database import _initialize_v1

    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as db:
        _initialize_v1(db)
        db.execute("UPDATE conversations SET title = 'Straße 100%' WHERE id = 3")
        db.execute("UPDATE messages SET content = 'Unique Needle' WHERE id = 2")
    async with running() as api:
        matches = (await api.get("/api/conversations", params={"q": "STRASSE"})).json()
        assert len(matches) == 1 and matches[0]["pinned"] is False
        assert (await api.get("/api/conversations", params={"q": "%"})).json() == matches
        hits = (await api.get("/api/conversations?q=NeEDlE")).json()
        assert [m["id"] for m in hits] == [1]
        url = "/api/conversations/3"
        assert (await api.patch(url, json={"pinned": "no"})).status_code == 422
        assert (await api.patch(url, json={"pinned": True})).json()["pinned"] is True
        assert (await api.patch(url, json={"title": "New name"})).json()["pinned"] is True
    async with running() as api:
        assert (await api.get("/api/conversations")).json()[0]["title"] == "New name"
        assert (await api.get(url)).json()["pinned"] is True
        assert (await api.patch(url, json={"pinned": False})).json()["pinned"] is False


async def test_regenerate_and_edit_latest(client):
    url = "/api/conversations/1"
    before = (await client.get(url)).json()["messages"]
    body = {"conversation_id": 1, "replace_id": before[-1]["id"],
            "last_id": before[-1]["id"], "content": "ignored for regeneration"}
    result = events(await client.post("/api/chat", json=body))
    assert result[0]["conversation"]["id"] == 1
    first = (await client.get(url)).json()["messages"]
    assert first[:-1] == before[:-1]
    assert first[-1]["content"] == "The Lake of Stars"
    assert first[-1]["id"] != before[-1]["id"]
    body.update(replace_id=first[-2]["id"], last_id=first[-1]["id"], content="Hi there")
    events(await client.post("/api/chat", json=body))
    after = (await client.get(url)).json()["messages"]
    assert after[:-2] == before[:-2]
    assert after[-2]["content"] == "Hi there"
    assert after[-1]["content"] == demo.reply(["Hi there"])
    assert (await client.post("/api/chat", json=body)).status_code == 409
    assert (await client.get(url)).json()["messages"] == after


@pytest.mark.parametrize("regenerate", [False, True])
async def test_fork_preserves_original_and_only_copies_prefix(client, regenerate, monkeypatch):
    async def fast_reply(history, stop, previous):
        yield "new text"

    monkeypatch.setattr(demo, "generate", fast_reply)
    url = "/api/conversations/1"
    events(await client.post("/api/chat", json={"conversation_id": 1, "content": "Next"}))
    original = (await client.get(url)).json()
    lines = original["messages"]
    body = {"conversation_id": 1, "replace_id": lines[3 if regenerate else 2]["id"],
            "last_id": lines[-1]["id"], "content": "An edited prompt"}
    result = events(await client.post("/api/chat", json=body))
    new_id = result[0]["conversation"]["id"]
    assert new_id != 1
    assert (await client.get(url)).json() == original
    fork = (await client.get(f"/api/conversations/{new_id}")).json()
    expected = [m["content"] for m in lines[:2]]
    expected += [lines[2]["content"] if regenerate else body["content"], "new text"]
    assert [m["content"] for m in fork["messages"]] == expected
    assert [m["role"] for m in fork["messages"]] == ["user", "assistant"] * 2


async def test_invalid_replacement(client):
    before = (await client.get("/api/conversations/1")).json()
    for fields, status in [
        ({"conversation_id": 1}, 422),
        ({"last_id": 4}, 422),
        ({"conversation_id": 2, "last_id": 6}, 409),
        ({"conversation_id": 1, "last_id": 3}, 409),
    ]:
        body = {"replace_id": 1, "content": "test", **fields}
        assert (await client.post("/api/chat", json=body)).status_code == status
    assert (await client.get("/api/conversations/1")).json() == before
    assert len((await client.get("/api/conversations")).json()) == 5


async def test_stop_before_replacement_done_preserves_original(client, monkeypatch):
    ready = asyncio.Event()

    async def delayed(history, stop, previous):
        yield "A partial reply"
        ready.set()
        await asyncio.wait_for(stop.wait(), timeout=2)

    monkeypatch.setattr(demo, "generate", delayed)
    url = "/api/conversations/1"
    before = (await client.get(url)).json()
    body = {"conversation_id": 1, "replace_id": 3, "last_id": 4, "content": "New question"}
    pending = asyncio.create_task(client.post("/api/chat", json=body))
    await asyncio.wait_for(ready.wait(), timeout=2)
    assert (await client.post(url + "/stop")).status_code == 204
    assert events(await pending)[-1]["status"] == "stopped"
    assert (await client.get(url)).json() == before
