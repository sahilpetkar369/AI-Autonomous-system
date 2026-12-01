import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import api_bridge

BRIDGE_TOKEN = "test-bridge-token-" + ("x" * 40)


class ApiBridgeTests(unittest.TestCase):
    def test_health_endpoint(self) -> None:
        with patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": BRIDGE_TOKEN}):
            with TestClient(api_bridge.api) as client:
                response = client.get("/healthz")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_research_route_returns_orchestrator_response(self) -> None:
        with (
            patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": BRIDGE_TOKEN}),
            patch.object(
                api_bridge,
                "supervisor_node",
                return_value={"route": "research"},
            ) as supervisor,
            patch.object(
                api_bridge,
                "research_node",
                return_value={"response": "Research summary."},
            ) as research,
            TestClient(api_bridge.api) as client,
        ):
            response = client.post(
                "/luxion/run",
                headers={"x-luxion-token": BRIDGE_TOKEN},
                json={"prompt": "Search for recent research."},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"route": "research", "response": "Research summary."},
        )
        supervisor.assert_called_once_with(
            {"user_input": "Search for recent research.", "route": "", "response": ""}
        )
        research.assert_called_once_with(
            {
                "user_input": "Search for recent research.",
                "route": "research",
                "response": "",
            }
        )

    def test_review_paper_route_returns_orchestrator_response(self) -> None:
        with (
            patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": BRIDGE_TOKEN}),
            patch.object(
                api_bridge,
                "supervisor_node",
                return_value={"route": "review_paper"},
            ),
            patch.object(
                api_bridge,
                "review_paper_node",
                return_value={"response": "Review summary."},
            ) as review_paper,
            TestClient(api_bridge.api) as client,
        ):
            response = client.post(
                "/luxion/run",
                headers={"x-luxion-token": BRIDGE_TOKEN},
                json={"prompt": "Review this academic paper."},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"route": "review_paper", "response": "Review summary."},
        )
        review_paper.assert_called_once_with(
            {
                "user_input": "Review this academic paper.",
                "route": "review_paper",
                "response": "",
            }
        )

    def test_missing_or_invalid_token_is_rejected(self) -> None:
        with (
            patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": BRIDGE_TOKEN}),
            patch.object(api_bridge, "supervisor_node") as supervisor,
            TestClient(api_bridge.api) as client,
        ):
            missing = client.post("/luxion/run", json={"prompt": "Research this."})
            invalid = client.post(
                "/luxion/run",
                headers={"x-luxion-token": "wrong-token"},
                json={"prompt": "Research this."},
            )

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(invalid.status_code, 401)
        supervisor.assert_not_called()

    def test_interactive_route_is_rejected_without_running_agent(self) -> None:
        with (
            patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": BRIDGE_TOKEN}),
            patch.object(
                api_bridge,
                "supervisor_node",
                return_value={"route": "coding"},
            ),
            patch.object(api_bridge, "research_node") as research,
            patch.object(api_bridge, "review_paper_node") as review_paper,
            TestClient(api_bridge.api) as client,
        ):
            response = client.post(
                "/luxion/run",
                headers={"x-luxion-token": BRIDGE_TOKEN},
                json={"prompt": "Create a Python script."},
            )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"]["route"], "coding")
        research.assert_not_called()
        review_paper.assert_not_called()

    def test_blank_prompt_is_rejected(self) -> None:
        with (
            patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": BRIDGE_TOKEN}),
            patch.object(api_bridge, "supervisor_node") as supervisor,
            TestClient(api_bridge.api) as client,
        ):
            response = client.post(
                "/luxion/run",
                headers={"x-luxion-token": BRIDGE_TOKEN},
                json={"prompt": "   "},
            )

        self.assertEqual(response.status_code, 422)
        supervisor.assert_not_called()

    def test_short_bridge_token_fails_startup_validation(self) -> None:
        with patch.dict(os.environ, {"LUXION_BRIDGE_TOKEN": "too-short"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "at least 32 characters"):
                api_bridge._configured_token()


if __name__ == "__main__":
    unittest.main()
