
import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class EvaluationSample(BaseModel):
    """One manually labelled evaluation example."""

    question: str
    reference_answer: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    document_id: str | None = None
    is_answerable: bool = True

    @model_validator(mode="after")
    def validate_sample(self):
        if not self.question.strip():
            raise ValueError("Question cannot be empty")

        if not self.reference_answer.strip():
            raise ValueError("Reference answer cannot be empty")

        if self.is_answerable and not self.relevant_chunk_ids:
            raise ValueError(
                "Answerable samples need relevant chunk IDs"
            )

        if not self.is_answerable and self.relevant_chunk_ids:
            raise ValueError(
                "Unanswerable samples cannot have relevant chunk IDs"
            )

        if len(self.relevant_chunk_ids) != len(
            set(self.relevant_chunk_ids)
        ):
            raise ValueError("Relevant chunk IDs must be unique")

        return self


class EvaluationDataset(BaseModel):
    """A collection of labelled evaluation samples."""

    samples: list[EvaluationSample]

    @model_validator(mode="after")
    def validate_dataset(self):
        if not self.samples:
            raise ValueError("Evaluation dataset cannot be empty")

        return self


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "evaluation_dataset.json"
)


def load_dataset(
    path: str | Path = DEFAULT_DATASET_PATH,
) -> EvaluationDataset:
    """Load and validate the evaluation dataset."""

    dataset_path = Path(path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return EvaluationDataset.model_validate(data)
