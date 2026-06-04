"""
Integration tests for FastAPI endpoints.
Requires a running PostgreSQL + Redis instance (use docker-compose).

Run with:
    pytest tests/integration/test_api.py -v
"""
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

from shared.models.database import Base
from services.user_service.main import app as user_app
from services.item_service.main import app as item_app

TEST_DB_URL = "postgresql+asyncpg://recuser:recpass@localhost:5432/recdb_test"

engine = create_async_engine(TEST_DB_URL, echo=False)
TestSession = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture(scope="module", autouse=True)
async def setup_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def user_client():
    async with AsyncClient(
        transport=ASGITransport(app=user_app),
        base_url="http://test",
    ) as client:
        yield client


@pytest_asyncio.fixture
async def item_client():
    async with AsyncClient(
        transport=ASGITransport(app=item_app),
        base_url="http://test",
    ) as client:
        yield client


@pytest_asyncio.fixture
async def auth_token(user_client):
    """Register + login, return bearer token."""
    await user_client.post("/auth/register", json={
        "username": "testuser_int",
        "email": "testuser_int@example.com",
        "password": "securepass123",
        "age": 28,
        "location": "London",
        "interests": ["sci-fi", "drama"],
    })
    resp = await user_client.post("/auth/login", json={
        "email": "testuser_int@example.com",
        "password": "securepass123",
    })
    assert resp.status_code == 200
    return resp.json()["access_token"]


class TestUserService:
    @pytest.mark.asyncio
    async def test_health(self, user_client):
        resp = await user_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_register_success(self, user_client):
        resp = await user_client.post("/auth/register", json={
            "username": "newuser_reg",
            "email": "newuser_reg@example.com",
            "password": "password123",
            "age": 25,
            "interests": ["action"],
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["username"] == "newuser_reg"
        assert "id" in data
        assert "hashed_password" not in data

    @pytest.mark.asyncio
    async def test_register_duplicate_email(self, user_client):
        payload = {
            "username": "dup_user_a",
            "email": "dup@example.com",
            "password": "password123",
        }
        await user_client.post("/auth/register", json=payload)
        payload["username"] = "dup_user_b"
        resp = await user_client.post("/auth/register", json=payload)
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_login_success(self, user_client):
        await user_client.post("/auth/register", json={
            "username": "loginuser",
            "email": "loginuser@example.com",
            "password": "mypassword",
        })
        resp = await user_client.post("/auth/login", json={
            "email": "loginuser@example.com",
            "password": "mypassword",
        })
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    @pytest.mark.asyncio
    async def test_login_wrong_password(self, user_client):
        await user_client.post("/auth/register", json={
            "username": "wrongpass_user",
            "email": "wrongpass@example.com",
            "password": "correct_password",
        })
        resp = await user_client.post("/auth/login", json={
            "email": "wrongpass@example.com",
            "password": "wrong_password",
        })
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_get_user_authenticated(self, user_client, auth_token):
        me = await user_client.post("/auth/login", json={
            "email": "testuser_int@example.com",
            "password": "securepass123",
        })
        token = me.json()["access_token"]

        register_resp = await user_client.post("/auth/register", json={
            "username": "viewable_user",
            "email": "viewable@example.com",
            "password": "pass1234",
        })
        user_id = register_resp.json()["id"]

        resp = await user_client.get(
            f"/users/{user_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["id"] == user_id

    @pytest.mark.asyncio
    async def test_get_user_unauthenticated(self, user_client):
        resp = await user_client.get("/users/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 401


class TestItemService:
    @pytest.mark.asyncio
    async def test_health(self, item_client):
        resp = await item_client.get("/health")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_create_item(self, item_client, auth_token):
        resp = await item_client.post(
            "/items",
            json={
                "title": "Interstellar",
                "category": "movie",
                "description": "Space epic",
                "tags": ["sci-fi", "space"],
                "metadata": {"director": "Nolan"},
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["title"] == "Interstellar"
        assert "id" in data

    @pytest.mark.asyncio
    async def test_get_item(self, item_client, auth_token):
        create = await item_client.post(
            "/items",
            json={
                "title": "Arrival",
                "category": "movie",
                "tags": ["sci-fi"],
                "metadata": {},
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        item_id = create.json()["id"]

        resp = await item_client.get(f"/items/{item_id}")
        assert resp.status_code == 200
        assert resp.json()["id"] == item_id

    @pytest.mark.asyncio
    async def test_list_items(self, item_client, auth_token):
        await item_client.post(
            "/items",
            json={"title": "Gravity", "category": "movie", "tags": [], "metadata": {}},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        resp = await item_client.get("/items")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_update_item(self, item_client, auth_token):
        create = await item_client.post(
            "/items",
            json={"title": "Old Title", "category": "movie", "tags": [], "metadata": {}},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        item_id = create.json()["id"]

        resp = await item_client.put(
            f"/items/{item_id}",
            json={"title": "New Title"},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["title"] == "New Title"

    @pytest.mark.asyncio
    async def test_delete_item(self, item_client, auth_token):
        create = await item_client.post(
            "/items",
            json={"title": "To Delete", "category": "movie", "tags": [], "metadata": {}},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        item_id = create.json()["id"]

        resp = await item_client.delete(
            f"/items/{item_id}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status_code == 204

        get_resp = await item_client.get(f"/items/{item_id}")
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_item_not_found(self, item_client):
        resp = await item_client.get("/items/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404
