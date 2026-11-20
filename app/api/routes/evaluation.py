
import logging
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import AppServices, get_services
from app.evaluation.dataset import load_dataset
from app.evaluation.evaluator import (
    RAGEvaluator,
    save_evaluation_report,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/evaluation",
    tags=["Evaluation"],
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_PATH = PROJECT_ROOT / "evaluation_report.json"


@router.post("/run")
def run_evaluation(
    services: AppServices = Depends(get_services),
):
    """Execute the configured RAG evaluation dataset."""

    try:
        # Load and validate evaluation dataset.
        dataset = load_dataset()

        # Build evaluator using shared RAG services.
        evaluator = RAGEvaluator(
            generator=services.rag_generator,
            generation_evaluator=services.generation_evaluator,
            k=5,
        )

        # Execute evaluation.
        report = evaluator.evaluate(dataset)

        # Save report.
        save_evaluation_report(
            report,
            output_path=REPORT_PATH,
        )

        return {
            "status": "completed",
            "report": report,
        }

    except Exception:
        logger.exception("RAG evaluation failed")

        raise HTTPException(
            status_code=500,
            detail="Evaluation failed. Check server logs.",
        )


@router.get("/report")
def get_evaluation_report(
    services: AppServices = Depends(get_services),
):
    """Retrieve the most recently saved evaluation report."""

    if not REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No evaluation report found. Run evaluation first.",
        )

    try:
        with REPORT_PATH.open("r", encoding="utf-8") as file:
            report = json.load(file)

        return {
            "status": "available",
            "report": report,
        }

    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read evaluation report")

        raise HTTPException(
            status_code=500,
            detail="Could not read evaluation report.",
        )
