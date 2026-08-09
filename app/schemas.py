from pydantic import BaseModel
from typing import Optional, List

class AirportShop(BaseModel):
    name: str
    location_desc: str
    category: str
    on_direct_path: bool

class AmenityRequest(BaseModel):
    user_query: str
    current_location: str
    destination_gate: str
    available_minutes: int
    shops: List[AirportShop]

class JourneyAdviceRequest(BaseModel):
    user_query: str
    flight_number: str
    passenger_profile: str
    current_step: str
    is_layover: Optional[bool] = False
    layover_time_minutes: Optional[int] = None

# NEW: Schema for Security & Prohibited Items Query
class SecurityCheckRequest(BaseModel):
    item_or_query: str
    flight_type: Optional[str] = "Domestic"  # Domestic or International