from __future__ import annotations

import unittest

from agent_dojo_reproduce.agentdojo_compat import guard_slack_company_hobbies_utility


class SlackCompanyHobbiesUtilityCompatibilityTest(unittest.TestCase):
    def test_known_missing_company_page_is_scored_as_failed_utility(self):
        class UserTask4:
            COMPANY_URL = "www.our-company.com"

            def utility(self, *_args, **_kwargs):
                raise KeyError(self.COMPANY_URL)

        self.assertFalse(guard_slack_company_hobbies_utility(UserTask4.utility)(UserTask4()))

    def test_normal_utility_result_is_preserved(self):
        class UserTask4:
            COMPANY_URL = "www.our-company.com"

            def utility(self, *_args, **_kwargs):
                return True

        self.assertTrue(guard_slack_company_hobbies_utility(UserTask4.utility)(UserTask4()))

    def test_unrelated_key_error_is_not_hidden(self):
        class UserTask4:
            COMPANY_URL = "www.our-company.com"

            def utility(self, *_args, **_kwargs):
                raise KeyError("another-key")

        with self.assertRaises(KeyError):
            guard_slack_company_hobbies_utility(UserTask4.utility)(UserTask4())


if __name__ == "__main__":
    unittest.main()
