from typing import Literal

from pydantic import BaseModel, Field


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    satellite_name: str | None = None
    epoch: str | None = None


class ValidationReport(BaseModel):
    is_valid: bool = True
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    checked_segments: int = 0
    checked_states: int = 0

    def add_error(
        self,
        code: str,
        message: str,
        satellite_name: str | None = None,
        epoch: str | None = None,
    ) -> None:
        self.errors.append(
            ValidationIssue(
                severity="error",
                code=code,
                message=message,
                satellite_name=satellite_name,
                epoch=epoch,
            )
        )
        self.is_valid = False

    def add_warning(
        self,
        code: str,
        message: str,
        satellite_name: str | None = None,
        epoch: str | None = None,
    ) -> None:
        self.warnings.append(
            ValidationIssue(
                severity="warning",
                code=code,
                message=message,
                satellite_name=satellite_name,
                epoch=epoch,
            )
        )
