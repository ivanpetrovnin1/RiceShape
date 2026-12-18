import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

config = json.loads(Path("configs/config.json").read_text())


class Grain(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False,
        json_schema_extra={"examples": [{"area": 15600, "major": 205, "minor": 99}]},
    )
    area: int = Field(gt=0, le=50000)
    major: float = Field(gt=0, le=400)
    minor: float = Field(gt=0, le=400)

    @model_validator(mode="after")
    def check_axes(self):
        if self.minor > self.major:
            raise ValueError("minor must be <= major")
        return self


def get_features(grain: Grain, version: str) -> list:
    return [getattr(grain, name) for name in config[version]]


def get_model():
    return make_pipeline(
        StandardScaler(), LogisticRegression(random_state=config["seed"], max_iter=500)
    )


def predict(model, grain: Grain, version: str) -> str:
    return str(model.predict([get_features(grain, version)])[0])
