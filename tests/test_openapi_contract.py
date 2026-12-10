"""Generate bounded API contract cases against isolated in-process fixtures."""

from __future__ import annotations

import sys

import pytest

if sys.version_info < (3, 11):
    pytest.skip(
        "Schemathesis requires Python 3.11+; regular compatibility tests still run",
        allow_module_level=True,
    )

import schemathesis
from hypothesis import settings
from schemathesis.python.asgi import ASGIClient

from src import app as api
from src.cache import SimpleCache
from src.config import get_settings
from src.store import InMemoryStore


@pytest.fixture(scope="module")
def api_schema():
    config = schemathesis.Config.from_dict(
        {
            "generation": {"max-examples": 20, "mode": "all", "deterministic": True},
            "operations": [
                {
                    "include-name": "POST /ask",
                    # A well-formed question can be refused for lack of citation evidence.
                    "checks": {
                        "positive_data_acceptance": {
                            "expected-statuses": ["2xx", "3xx", 400, 401, 403, 404, 409, 429]
                        }
                    },
                }
            ],
        }
    )
    schema = schemathesis.openapi.from_dict(api.app.openapi(), config=config)
    schema.app = api.app
    return schema


schema = schemathesis.pytest.from_fixture("api_schema")


@schema.parametrize()
@settings(max_examples=20, derandomize=True, deadline=None)
def test_openapi_contract(case):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(get_settings(), "llm_provider", "mock")
        patch.setattr(api, "store", InMemoryStore.from_samples(), raising=False)
        api.cache = SimpleCache(ttl_seconds=60, max_size=20)
        patch.setattr(
            api,
            "request_metrics",
            {"total_requests": 0, "successful_requests": 0, "failed_requests": 0},
        )
        with ASGIClient(api.app) as client:
            response = case.call(session=client)
            case.validate_response(response)
            if response.status_code == 400:
                assert set(response.json()) == {"detail"}
                assert response.json()["detail"]
