from enum import Enum

from pydantic import BaseModel, Field


class CodeFlag(str, Enum):
    no_meat_evidence = "no_meat_evidence"
    weak_support = "weak_support"


class CodedFinding(BaseModel):
    icd10: str = Field(
        ...,
        pattern=r"^[A-Z][0-9]{2}(\.[A-Z0-9]{1,4})?$",
        description="ICD-10-CM code, e.g. E11.9",
    )
    hcc: int | None = Field(
        default=None,
        ge=1,
        description="CMS-HCC v28 category number, if applicable",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_span: str = Field(
        ...,
        min_length=1,
        description="Exact substring from the source note that justifies this code",
    )
    flags: list[CodeFlag] = Field(default_factory=list)
