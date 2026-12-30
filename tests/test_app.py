import unittest
from unittest.mock import patch

from app import _conversations, app
from src.helper import RepositoryInputError, normalize_github_url


class FakeQAChain:
    def invoke(self, inputs):
        return {"answer": f"Answer to: {inputs['question']}"}


class GitHubURLTests(unittest.TestCase):
    def test_normalizes_repository_page_and_git_urls(self):
        self.assertEqual(
            normalize_github_url("https://www.github.com/example/project/?tab=readme"),
            "https://github.com/example/project.git",
        )
        self.assertEqual(
            normalize_github_url("https://github.com/example/project.git"),
            "https://github.com/example/project.git",
        )

    def test_rejects_non_github_and_non_repository_urls(self):
        for url in (
            "http://github.com/example/project",
            "https://example.com/example/project",
            "https://github.com/example/project/tree/main",
            "https://user@github.com/example/project",
        ):
            with self.subTest(url=url):
                with self.assertRaises(RepositoryInputError):
                    normalize_github_url(url)


class FlaskChatTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True, SECRET_KEY="test-secret")
        self.client = app.test_client()
        with app.app_context():
            _conversations.clear()

    def tearDown(self):
        with app.app_context():
            _conversations.clear()

    def test_invalid_repository_is_shown_without_indexing(self):
        with patch("src.helper.Repo.clone_from") as clone:
            response = self.client.post(
                "/repository",
                data={"repository_url": "https://example.com/not-a-repository"},
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"public HTTPS repository URL from github.com", response.data)
        clone.assert_not_called()

    def test_repository_can_be_indexed_and_queried(self):
        with patch(
            "app.create_qa_chain",
            return_value=(
                FakeQAChain(),
                "https://github.com/example/project.git",
                3,
                5,
            ),
        ):
            indexed = self.client.post(
                "/repository",
                data={"repository_url": "https://github.com/example/project"},
                follow_redirects=True,
            )

        self.assertEqual(indexed.status_code, 200)
        self.assertIn(b"Indexed 3 source documents into 5 chunks", indexed.data)
        self.assertIn(b"Repository chat", indexed.data)

        answer = self.client.post(
            "/chat",
            data={"question": "Where is the entry point?"},
            follow_redirects=True,
        )

        self.assertEqual(answer.status_code, 200)
        self.assertIn(b"Answer to: Where is the entry point?", answer.data)
