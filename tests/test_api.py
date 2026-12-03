
"""HinglishSense application and API tests."""

import unittest
from pathlib import Path

from webapp.app import app


class TestHinglishSenseAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()

    # ==========================================
    # WEBSITE PAGES
    # ==========================================

    def test_01_website_pages(self):

        for route in [
            "/",
            "/analyzer",
            "/insights",
            "/about",
        ]:

            with self.subTest(route=route):

                response = self.client.get(route)

                self.assertEqual(
                    response.status_code, 200
                )

                self.assertIn(
                    b"HinglishSense",
                    response.data,
                )

    # ==========================================
    # API AVAILABILITY
    # ==========================================

    def test_02_health_endpoint(self):

        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["status"], "healthy")

        self.assertEqual(
            set(data["supported_tasks"]),
            {"LID", "MLI", "POS", "NER", "MT", "TN"},
        )

    def test_03_model_information(self):

        response = self.client.get("/api/models")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(
            data["total_parameters"],
            578242717,
        )

        self.assertEqual(
            data["linguistic"]["parameters"],
            278065949,
        )

        self.assertEqual(
            data["generative"]["parameters"],
            300176768,
        )

    def test_04_evaluation_endpoint(self):

        response = self.client.get("/api/evaluation")

        self.assertEqual(response.status_code, 200)

        self.assertTrue(response.is_json)

        self.assertTrue(response.get_json())

    def test_05_evaluation_files(self):

        response = self.client.get(
            "/api/evaluation/files"
        )

        self.assertEqual(response.status_code, 200)

        files = response.get_json()["files"]

        self.assertGreater(len(files), 0)

        for filename in files:

            with self.subTest(filename=filename):

                with self.client.get(
                    f"/api/evaluation/csv/{filename}"
                    ) as result:

                    self.assertEqual(result.status_code, 200)
                    self.assertGreater(len(result.data), 0)

    def test_06_figures(self):

        response = self.client.get("/api/figures")

        self.assertEqual(response.status_code, 200)

        figures = response.get_json()["figures"]

        self.assertGreater(len(figures), 0)

        for filename in figures:

            with self.subTest(filename=filename):

                with self.client.get(
                    f"/figures/{filename}"
                ) as result:

                    self.assertEqual(result.status_code, 200)

                    self.assertTrue(
                        result.data.startswith(b"\x89PNG\r\n\x1a\n")
                    )
        
    # ==========================================
    # INPUT VALIDATION
    # ==========================================

    def test_07_empty_input(self):

        for text in ["", " ", "\n\t"]:

            response = self.client.post(
                "/api/analyze",
                json={
                    "text": text,
                    "tasks": ["LID"],
                },
            )

            self.assertEqual(
                response.status_code, 400
            )

    def test_08_invalid_text_type(self):

        for text in [None, 123, [], {}]:

            response = self.client.post(
                "/api/analyze",
                json={
                    "text": text,
                    "tasks": ["LID"],
                },
            )

            self.assertEqual(
                response.status_code, 400
            )

    def test_09_unsupported_task(self):

        response = self.client.post(
            "/api/analyze",
            json={
                "text": "Aaj mera exam hai.",
                "tasks": ["INVALID_TASK"],
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_10_empty_task_selection(self):

        response = self.client.post(
            "/api/analyze",
            json={
                "text": "Aaj mera exam hai.",
                "tasks": [],
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_11_invalid_task_type(self):

        response = self.client.post(
            "/api/analyze",
            json={
                "text": "Aaj mera exam hai.",
                "tasks": "LID",
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_12_non_json_request(self):

        response = self.client.post(
            "/api/analyze",
            data="Aaj mera exam hai.",
            content_type="text/plain",
        )

        self.assertEqual(response.status_code, 415)

    def test_13_malformed_json(self):

        response = self.client.post(
            "/api/analyze",
            data="{invalid json",
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)

    def test_14_long_input(self):

        health = self.client.get(
            "/api/health"
        ).get_json()

        limit = health["max_input_characters"]

        response = self.client.post(
            "/api/analyze",
            json={
                "text": "a" * (limit + 1),
                "tasks": ["LID"],
            },
        )

        self.assertEqual(response.status_code, 400)

    # ==========================================
    # FILE ACCESS AND STATIC ASSETS
    # ==========================================

    def test_15_missing_evaluation_file(self):

        response = self.client.get(
            "/api/evaluation/csv/nonexistent.csv"
        )

        self.assertEqual(response.status_code, 404)

    def test_16_missing_figure(self):

        response = self.client.get(
            "/figures/nonexistent.png"
        )

        self.assertEqual(response.status_code, 404)

    def test_17_static_assets(self):

        for route in [
            "/static/css/style.css",
            "/static/js/main.js",
            "/static/js/analyzer.js",
            "/static/js/insights.js",
        ]:

            with self.subTest(route=route):

                with self.client.get(route) as response:

                    self.assertEqual(response.status_code, 200)
                    self.assertGreater(len(response.data), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
