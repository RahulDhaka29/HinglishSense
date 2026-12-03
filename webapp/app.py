
"""
HinglishSense — Flask Application.

Provides web pages, model information,
evaluation results and live NLP inference.
"""

import logging
import threading
import time
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
)

from webapp.config import (
    APP_NAME,
    APP_VERSION,
    HOST,
    PORT,
    WEBAPP_ROOT,
    FIGURE_ROOT,
    EVALUATION_ROOT,
    EVALUATION_SUMMARY,
    DEPLOYMENT_MANIFEST,
    SUPPORTED_TASKS,
    TASK_NAMES,
    MAX_INPUT_CHARACTERS,
    MODEL_LOADING_MODE,
    DEVICE,
)

from webapp.inference.preprocessing import (
    normalize_text,
    validate_tasks,
    InputValidationError,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==================================================
# APPLICATION INITIALIZATION
# ==================================================

app = Flask(
    __name__,
    template_folder=str(WEBAPP_ROOT / "templates"),
    static_folder=str(WEBAPP_ROOT / "static"),
)

app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
app.config["JSON_SORT_KEYS"] = False

app.json.ensure_ascii = False
app.json.sort_keys = False


# Prevent overlapping model inference requests.
inference_lock = threading.Lock()


# Import the inference engine only when needed.
# Flask can serve pages without importing PyTorch.

def get_engine():

    from webapp.inference.engine import engine

    return engine


# ==================================================
# GLOBAL TEMPLATE VARIABLES
# ==================================================

@app.context_processor
def inject_global_variables():

    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "task_names": TASK_NAMES,
        "supported_tasks": SUPPORTED_TASKS,
        "max_input_characters": MAX_INPUT_CHARACTERS,
    }


# ==================================================
# WEBSITE PAGES
# ==================================================

@app.get("/")
def home():

    return render_template(
        "index.html",
        active_page="home",
    )


@app.get("/analyzer")
def analyzer():

    return render_template(
        "analyzer.html",
        active_page="analyzer",
    )


@app.get("/insights")
def insights():

    return render_template(
        "insights.html",
        active_page="insights",
    )


@app.get("/about")
def about():

    return render_template(
        "about.html",
        active_page="about",
    )


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/api/health")
def health():

    return jsonify({
        "status": "healthy",
        "project": APP_NAME,
        "version": APP_VERSION,
        "device": DEVICE,
        "model_loading_mode": MODEL_LOADING_MODE,
        "supported_tasks": list(SUPPORTED_TASKS),
        "inference_busy": inference_lock.locked(),
        "max_input_characters": MAX_INPUT_CHARACTERS,
    })


# ==================================================
# MODEL INFORMATION
# ==================================================

@app.get("/api/models")
def models():

    return jsonify({
        "project": APP_NAME,
        "total_parameters": (
            DEPLOYMENT_MANIFEST["total_parameters"]
        ),
        "linguistic": {
            "architecture": (
                DEPLOYMENT_MANIFEST["linguistic"]
                ["architecture"]
            ),
            "parameters": (
                DEPLOYMENT_MANIFEST["linguistic"]
                ["parameters"]
            ),
            "tasks": ["LID", "MLI", "POS", "NER"],
        },
        "generative": {
            "architecture": (
                DEPLOYMENT_MANIFEST["generative"]
                ["architecture"]
            ),
            "parameters": (
                DEPLOYMENT_MANIFEST["generative"]
                ["parameters"]
            ),
            "tasks": ["MT", "TN"],
        },
        "limitations": DEPLOYMENT_MANIFEST["limitations"],
    })


# ==================================================
# LIVE TEXT ANALYSIS API
# ==================================================

@app.post("/api/analyze")
def analyze():

    if not request.is_json:

        return jsonify({
            "status": "error",
            "message": "Request must contain JSON data.",
        }), 415

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):

        return jsonify({
            "status": "error",
            "message": "Invalid JSON request.",
        }), 400

    try:

        text = normalize_text(payload.get("text"))
        tasks = validate_tasks(payload.get("tasks"))

    except InputValidationError as error:

        return jsonify({
            "status": "error",
            "message": str(error),
        }), 400

    # Reject overlapping inference instead of
    # loading multiple models simultaneously.

    if not inference_lock.acquire(blocking=False):

        return jsonify({
            "status": "busy",
            "message": (
                "Another analysis is currently running. "
                "Please try again shortly."
            ),
        }), 429

    started = time.perf_counter()

    try:

        logger.info(
            "Analysis requested | Characters: %s | Tasks: %s",
            len(text),
            ", ".join(tasks),
        )

        engine = get_engine()

        results = engine.analyze(
            text,
            tasks=tasks,
        )

        logger.info(
            "Analysis completed in %.2f seconds",
            time.perf_counter() - started,
        )

        return jsonify(results)

    except InputValidationError as error:

        return jsonify({
            "status": "error",
            "message": str(error),
        }), 400

    except MemoryError:

        logger.exception("Insufficient inference memory.")

        return jsonify({
            "status": "error",
            "message": (
                "Insufficient memory for inference. "
                "Try selecting fewer NLP tasks."
            ),
        }), 503

    except Exception:

        logger.exception("Unexpected inference failure.")

        return jsonify({
            "status": "error",
            "message": (
                "An internal inference error occurred. "
                "Please check the server logs."
            ),
        }), 500

    finally:

        inference_lock.release()


# ==================================================
# EVALUATION DATA API
# ==================================================

@app.get("/api/evaluation")
def evaluation():

    return jsonify(EVALUATION_SUMMARY)


@app.get("/api/evaluation/files")
def evaluation_files():

    return jsonify({
        "files": sorted(
            path.name
            for path in EVALUATION_ROOT.glob("*.csv")
        )
    })


@app.get("/api/evaluation/csv/<filename>")
def evaluation_csv(filename):

    allowed_files = {
        path.name
        for path in EVALUATION_ROOT.glob("*.csv")
    }

    if filename not in allowed_files:

        return jsonify({
            "status": "error",
            "message": "Evaluation file not found.",
        }), 404

    return send_from_directory(
        EVALUATION_ROOT,
        filename,
    )


@app.get("/api/figures")
def figures():

    return jsonify({
        "figures": sorted(
            path.name
            for path in FIGURE_ROOT.glob("*.png")
        )
    })


@app.get("/figures/<filename>")
def serve_figure(filename):

    allowed_files = {
        path.name
        for path in FIGURE_ROOT.glob("*.png")
    }

    if filename not in allowed_files:

        return jsonify({
            "status": "error",
            "message": "Figure not found.",
        }), 404

    return send_from_directory(
        FIGURE_ROOT,
        filename,
    )


# ==================================================
# ERROR HANDLING
# ==================================================

@app.errorhandler(413)
def request_too_large(error):

    return jsonify({
        "status": "error",
        "message": "The request is too large.",
    }), 413


# ==================================================
# LOCAL DEVELOPMENT SERVER
# ==================================================

if __name__ == "__main__":

    print("=" * 70)
    print("HINGLISHSENSE — NLP WEB APPLICATION")
    print("=" * 70)

    print(f"Server: http://{HOST}:{PORT}")
    print(f"Device: {DEVICE}")
    print(f"Model loading: {MODEL_LOADING_MODE}")
    print("Model initialization: Lazy")
    print("Supported tasks:", ", ".join(SUPPORTED_TASKS))
    print("=" * 70)

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        use_reloader=False,
        threaded=True,
    )
