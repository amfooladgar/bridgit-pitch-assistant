from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List
from bridgit_pitch.service.pitch import PitchService
from bridgit_pitch.models import UserContext

app = FastAPI(title="Bridgit Pitch Assistant", version="0.1.0")
svc = PitchService()


class PitchRequest(BaseModel):
    user_id: str = Field(..., examples=["u_ali"])
    name: str = Field(..., examples=["Ali"])
    role: str = Field(..., examples=["Founder-Engineer (Cloud/ML)"])
    skills: List[str] = Field(default_factory=list, examples=[["Kubernetes","LLMs","Predictive modeling"]])
    goal: str = Field(..., examples=["connect with healthtech investors"])
    sector: str = Field("", examples=["HealthTech"])
    event: str = Field("", examples=["NYC HealthTech Meetup"])
    length: str = Field("20s", examples=["one-liner","20s","30s"])
    style: str = Field("confident", examples=["confident","casual","formal","witty"])


class PitchResponse(BaseModel):
    pitch: str
    used_example_ids: List[str]
    source_breakdown: List[str]


@app.post("/pitch", response_model=PitchResponse)
def pitch(req: PitchRequest) -> PitchResponse:
    ctx = UserContext(**req.model_dump())
    res = svc.draft(ctx)
    return PitchResponse(**res)
