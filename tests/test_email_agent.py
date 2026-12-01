import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents import email_agent


class EmailAgentTests(unittest.TestCase):
    def test_calendar_creation_requires_approval(self) -> None:
        action_json = json.dumps(
            {
                "action": "create_event",
                "summary": "Project review",
                "start": "2026-12-02T10:00:00+05:30",
                "end": "2026-12-02T10:30:00+05:30",
            }
        )
        with (
            patch.object(
                email_agent,
                "email_llm",
                Mock(invoke=Mock(return_value=SimpleNamespace(content=action_json))),
            ),
            patch.object(email_agent.requests, "post") as post,
        ):
            result = email_agent.run_email_calendar_agent(
                "Schedule a project review tomorrow at 10", lambda _: False
            )

        self.assertEqual(result, "Calendar event creation cancelled.")
        post.assert_not_called()

    def test_draft_post_uses_configured_auth_and_payload(self) -> None:
        action_json = json.dumps(
            {
                "action": "draft_email",
                "to": "person@example.com",
                "subject": "Project update",
                "body": "The project is on track.",
            }
        )
        response = Mock(status_code=200)
        response.json.return_value = {
            "status": "ok",
            "action": "draft_email",
            "result": {"id": "draft-1"},
        }
        approval_prompts: list[str] = []
        with (
            patch.object(
                email_agent,
                "email_llm",
                Mock(invoke=Mock(return_value=SimpleNamespace(content=action_json))),
            ),
            patch.object(email_agent.requests, "post", return_value=response) as post,
            patch.dict(
                os.environ,
                {
                    "N8N_WEBHOOK_AUTH_HEADER": "X-Luxion-Token",
                    "N8N_WEBHOOK_AUTH_TOKEN": "test-token",
                    "N8N_WEBHOOK_URL": "http://localhost:5678/webhook/luxion",
                },
                clear=False,
            ),
        ):
            result = email_agent.run_email_calendar_agent(
                "Draft a project update email",
                lambda prompt: approval_prompts.append(prompt) is None,
            )

        self.assertIn("Gmail draft request completed", result)
        self.assertIn("The project is on track.", approval_prompts[0])
        post.assert_called_once_with(
            "http://localhost:5678/webhook/luxion",
            headers={"X-Luxion-Token": "test-token"},
            json={
                "action": "draft_email",
                "to": "person@example.com",
                "subject": "Project update",
                "body": "The project is on track.",
            },
            timeout=30,
        )

    def test_summarize_uses_raw_messages_from_webhook_response(self) -> None:
        action_json = json.dumps({"action": "summarize_emails"})
        response = Mock(status_code=200)
        response.json.return_value = {
            "status": "ok",
            "action": "summarize_emails",
            "result": [{"subject": "Update", "from": "Alex"}],
        }
        with (
            patch.object(
                email_agent,
                "email_llm",
                Mock(
                    invoke=Mock(
                        side_effect=[
                            SimpleNamespace(content=action_json),
                            SimpleNamespace(content="Alex sent an update."),
                        ]
                    )
                ),
            ),
            patch.object(email_agent.requests, "post", return_value=response),
        ):
            result = email_agent.run_email_calendar_agent("Summarize my unread emails")

        self.assertEqual(result, "Alex sent an update.")
        response.raise_for_status.assert_called_once()

    def test_webhook_error_status_raises_clear_error(self) -> None:
        action_json = json.dumps(
            {
                "action": "draft_email",
                "to": "person@example.com",
                "subject": "Project update",
                "body": "The project is on track.",
            }
        )
        response = Mock(status_code=200)
        response.json.return_value = {
            "status": "error",
            "message": "Google credentials are missing.",
        }
        with (
            patch.object(
                email_agent,
                "email_llm",
                Mock(invoke=Mock(return_value=SimpleNamespace(content=action_json))),
            ),
            patch.object(email_agent.requests, "post", return_value=response),
        ):
            with self.assertRaisesRegex(RuntimeError, "Google credentials are missing"):
                email_agent.run_email_calendar_agent(
                    "Draft a project update email", lambda _: True
                )

    def test_http_error_includes_workflow_error_message(self) -> None:
        response = Mock(status_code=500)
        response.raise_for_status.side_effect = email_agent.requests.HTTPError(
            "server error"
        )
        response.json.return_value = {
            "status": "error",
            "message": "Google Calendar credentials are missing.",
        }
        with (
            patch.dict(os.environ, {"N8N_WEBHOOK_URL": "http://localhost/webhook/luxion"}),
            patch.object(email_agent.requests, "post", return_value=response),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Google Calendar credentials are missing"
            ):
                email_agent._post_to_n8n({"action": "create_event"})

    def test_calendar_creation_posts_validated_payload(self) -> None:
        action_json = json.dumps(
            {
                "action": "create_event",
                "summary": "Project review",
                "start": "2026-12-02T10:00:00+05:30",
                "end": "2026-12-02T10:30:00+05:30",
            }
        )
        response = Mock(status_code=200)
        response.json.return_value = {
            "status": "ok",
            "action": "create_event",
            "result": {"id": "event-1"},
        }
        with (
            patch.object(
                email_agent,
                "email_llm",
                Mock(invoke=Mock(return_value=SimpleNamespace(content=action_json))),
            ),
            patch.object(email_agent.requests, "post", return_value=response) as post,
        ):
            result = email_agent.run_email_calendar_agent(
                "Create a calendar event", lambda _: True
            )

        self.assertIn("Calendar event request completed", result)
        self.assertEqual(
            post.call_args.kwargs["json"],
            {
                "action": "create_event",
                "summary": "Project review",
                "start": "2026-12-02T10:00:00+05:30",
                "end": "2026-12-02T10:30:00+05:30",
            },
        )

    def test_webhook_auth_accepts_luxion_environment_variable_names(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LUXION_N8N_AUTH_HEADER": "X-Luxion-Token",
                "LUXION_N8N_AUTH_TOKEN": "test-token",
            },
            clear=True,
        ):
            self.assertEqual(
                email_agent._webhook_headers(),
                {"X-Luxion-Token": "test-token"},
            )

    def test_webhook_auth_rejects_conflicting_environment_variable_names(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LUXION_N8N_AUTH_HEADER": "X-Luxion-Token",
                "LUXION_N8N_AUTH_TOKEN": "luxion-token",
                "N8N_WEBHOOK_AUTH_HEADER": "X-Luxion-Token",
                "N8N_WEBHOOK_AUTH_TOKEN": "other-token",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "must match"):
                email_agent._webhook_headers()

    def test_calendar_dates_require_timezone_and_valid_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone offset"):
            email_agent._validated_action(
                {
                    "action": "create_event",
                    "summary": "Project review",
                    "start": "2026-12-02T10:00:00",
                    "end": "2026-12-02T10:30:00",
                }
            )

    def test_explicit_send_request_never_calls_webhook(self) -> None:
        action_json = json.dumps(
            {
                "action": "draft_email",
                "to": "person@example.org",
                "subject": "Project update",
                "body": "The project is on track.",
            }
        )
        with (
            patch.object(
                email_agent,
                "email_llm",
                Mock(invoke=Mock(return_value=SimpleNamespace(content=action_json))),
            ),
            patch.object(email_agent.requests, "post") as post,
        ):
            result = email_agent.run_email_calendar_agent(
                "Send an email to this person", lambda _: True
            )

        self.assertIn("cannot send email", result)
        post.assert_not_called()

        with self.assertRaisesRegex(ValueError, "later than its start"):
            email_agent._validated_action(
                {
                    "action": "create_event",
                    "summary": "Project review",
                    "start": "2026-12-02T10:30:00+05:30",
                    "end": "2026-12-02T10:00:00+05:30",
                }
            )


if __name__ == "__main__":
    unittest.main()
