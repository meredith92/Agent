from pydantic import BaseModel
from typing import Optional


class MaskFeatures(BaseModel):
    valid_mask: bool
    mask_area: int
    mask_ratio: float
    bbox_width: int
    bbox_height: int
    bbox_area: Optional[int] = None
    extent: Optional[float] = None
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    offset_x: Optional[float] = None
    offset_y: Optional[float] = None
    normalized_offset_x: Optional[float] = None
    normalized_offset_y: Optional[float] = None
    center_distance_norm: Optional[float] = None
    aspect_ratio: Optional[float] = None
    perimeter: Optional[float] = None
    compactness: Optional[float] = None
    contour_complexity: Optional[float] = None
    solidity: Optional[float] = None
    num_connected_components: int
    largest_component_area: Optional[int] = None
    largest_component_ratio: Optional[float] = None
    small_component_count: Optional[int] = None
    hole_count: Optional[int] = None
    hole_area_ratio: Optional[float] = None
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