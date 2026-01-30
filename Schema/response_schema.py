from pydantic import BaseModel
from typing import List, Optional

class Prediction(BaseModel):
    primary_condition: str
    sub_type: Optional[str]
    confidence: float

class RecommendationItem(BaseModel):
    type: str
    target: str
    ingredients: List[str]
    products: List[str]
    usage: str
    frequency: str
    duration: str
    precautions: List[str]

class Recommendations(BaseModel):
    category: str
    condition: str
    items: List[RecommendationItem]

class SkinAnalysisResponse(BaseModel):
    status: str
    prediction: Prediction
    recommendations: Optional[Recommendations]
    disclaimer: str
