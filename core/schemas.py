from pydantic import BaseModel
from typing import Optional


class MaskFeatures(BaseModel):
    valid_mask: bool
    mask_area: int
    mask_ratio: float
    bbox_width: int
    bbox_height: int
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    offset_x: Optional[float] = None
    offset_y: Optional[float] = None
    aspect_ratio: Optional[float] = None
    num_connected_components: int
    touches_border: bool
    summary: str


class EdgeSAMResponse(BaseModel):
    ok: bool
    features: MaskFeatures
    mask_base64: str


class AgentDecision(BaseModel):
    decision: str
    confidence: float
    reason: str
    suggestion: str

class AgentArtifacts(BaseModel):
    mask_path: str
    overlay_path: str
    mask_url: str
    overlay_url: str
    original_url: str


class AgentResponse(BaseModel):
    ok: bool
    features: MaskFeatures
    decision: AgentDecision
    artifacts: AgentArtifacts