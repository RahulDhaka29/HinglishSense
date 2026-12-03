
"""Unified HinglishSense inference engine."""

import time
import logging

from webapp.config import (
    APP_NAME,
    APP_VERSION,
    DEVICE,
    LINGUISTIC_TASKS,
    GENERATIVE_TASKS,
)

from webapp.inference.model_loader import (
    model_manager,
)

from webapp.inference.preprocessing import (
    normalize_text,
    validate_tasks,
    describe_input,
)

from webapp.inference.linguistic import (
    analyze_linguistic,
)

from webapp.inference.generative import (
    generate_text,
)


logger = logging.getLogger(__name__)


class HinglishSenseEngine:

    def __init__(self, manager=None):

        self.manager = (
            manager
            if manager is not None
            else model_manager
        )

    def _run_linguistic(self, text, tasks):

        bundle = self.manager.get_linguistic()

        # Return only Python data, not model tensors.
        return analyze_linguistic(
            text,
            tasks,
            bundle,
        )

    def _run_generative(self, text, tasks):

        bundle = self.manager.get_generative()

        results = {}

        for task in tasks:

            results[task] = generate_text(
                text,
                task,
                bundle,
            )

        return results

    def analyze(self, text, tasks=None):

        started = time.perf_counter()

        text = normalize_text(text)
        tasks = validate_tasks(tasks)

        input_description = describe_input(text)

        input_description.pop("words")

        linguistic_tasks = [
            task for task in tasks
            if task in LINGUISTIC_TASKS
        ]

        generative_tasks = [
            task for task in tasks
            if task in GENERATIVE_TASKS
        ]

        response = {
            "project": APP_NAME,
            "version": APP_VERSION,
            "input": input_description,
            "requested_tasks": tasks,
            "linguistic": {},
            "generative": {},
            "timing": {},
        }

        # Serialize inference requests so separate
        # requests cannot load competing models.
        with self.manager.lock:

            if linguistic_tasks:

                stage_started = time.perf_counter()

                response["linguistic"] = (
                    self._run_linguistic(
                        text,
                        linguistic_tasks,
                    )
                )

                response["timing"]["linguistic_seconds"] = (
                    round(
                        time.perf_counter()
                        - stage_started,
                        4,
                    )
                )

            if generative_tasks:

                stage_started = time.perf_counter()

                response["generative"] = (
                    self._run_generative(
                        text,
                        generative_tasks,
                    )
                )

                response["timing"]["generative_seconds"] = (
                    round(
                        time.perf_counter()
                        - stage_started,
                        4,
                    )
                )

            response["model_status"] = (
                self.manager.status()
            )

        response["timing"]["total_seconds"] = round(
            time.perf_counter() - started, 4
        )

        response["device"] = DEVICE

        response["status"] = "success"

        return response

    def release_models(self):

        self.manager.release_all()


engine = HinglishSenseEngine()
