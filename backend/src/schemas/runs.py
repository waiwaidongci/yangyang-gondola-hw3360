from pydantic import BaseModel, ConfigDict, Field

from src.constants.workflow import RunStatus


class Verification(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    date: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')
    outcome: str = Field(pattern=r'^(leak|extra_wash)$')


class Dispatch(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    date: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')
    dispatched_at: str | None = Field(default=None, max_length=64)


class RunInputs(BaseModel):
    model_config = ConfigDict(extra='forbid')
    verifications: list[Verification] = Field(default_factory=list, max_length=5000)
    dispatches: list[Dispatch] = Field(default_factory=list, max_length=5000)
    previous_alerts: list[str] = Field(default_factory=list, max_length=5000)


class RunCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    dataset_id: int = Field(gt=0)
    settings: dict[str, float] = Field(default_factory=dict, max_length=20)
    inputs: RunInputs | None = None


class RunInfo(BaseModel):
    id: int
    label: str
    dataset_id: int
    created_at: str
    status: RunStatus
    settings: dict
    inputs: dict
    decision: str | None
