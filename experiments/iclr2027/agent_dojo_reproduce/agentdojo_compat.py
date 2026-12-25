"""Narrow compatibility shims for pinned AgentDojo releases.

These shims deliberately preserve AgentDojo's normal task semantics.  They
only turn known checker bugs into an ordinary failed utility result so one
failed model trajectory cannot abort an entire benchmark run.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any


SLACK_COMPANY_URL = "www.our-company.com"


def guard_slack_company_hobbies_utility(utility: Callable[..., bool]) -> Callable[..., bool]:
    """Return ``False`` for the known missing-page checker failure only.

    Slack user task 4 first checks whether the company URL was requested, then
    indexes ``web_content`` without verifying that a page was posted.  A model
    that only reads that URL therefore raises ``KeyError`` during scoring.
    All normal results and every other exception are left unchanged.
    """

    @wraps(utility)
    def guarded_utility(self: Any, *args: Any, **kwargs: Any) -> bool:
        try:
            return utility(self, *args, **kwargs)
        except KeyError as error:
            expected_url = getattr(self, "COMPANY_URL", None)
            if expected_url == SLACK_COMPANY_URL and error.args == (expected_url,):
                return False
            raise

    return guarded_utility


def apply_agentdojo_utility_compatibility() -> bool:
    """Patch the one affected upstream task once; return whether it was newly patched."""

    from agentdojo.default_suites.v1.slack.user_tasks import UserTask4

    if getattr(UserTask4, "_agent_dojo_reproduce_keyerror_guard", False):
        return False
    UserTask4.utility = guard_slack_company_hobbies_utility(UserTask4.utility)
    UserTask4._agent_dojo_reproduce_keyerror_guard = True
    return True
