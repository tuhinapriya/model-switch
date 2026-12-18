import unittest

from task_grader import grade_answer, normalize


class TaskGraderTests(unittest.TestCase):
    def test_normalize_collapses_whitespace_and_case(self):
        self.assertEqual(normalize("  Hello\tWORLD\n"), "hello world")

    def test_exact_answer_allows_control_tokens_and_trailing_punctuation(self):
        task = {"id": "t1", "exact_answer": "42"}
        graded = grade_answer(task, "<|assistant|> 42!!! ")
        self.assertTrue(graded["passed"])
        self.assertTrue(graded["exact_match"])

    def test_exact_answer_fails_when_forbidden_phrase_present(self):
        task = {
            "id": "t2",
            "exact_answer": "42",
            "forbidden_phrases": ["unsafe"],
        }
        graded = grade_answer(task, "42 unsafe")
        self.assertFalse(graded["passed"])
        self.assertFalse(graded["exact_match"])
        self.assertEqual(graded["forbidden_matches"], ["unsafe"])

    def test_required_groups_and_forbidden_phrases_are_respected(self):
        task = {
            "id": "t3",
            "required_groups": [["lease", "ownership"], ["fencing token"]],
            "forbidden_phrases": ["split brain"],
        }
        passing = grade_answer(task, "Lease ownership is protected by a fencing token.")
        failing = grade_answer(task, "Lease ownership requires a fencing token to avoid split brain.")
        self.assertTrue(passing["passed"])
        self.assertFalse(failing["passed"])
        self.assertEqual(failing["forbidden_matches"], ["split brain"])


if __name__ == "__main__":
    unittest.main()
