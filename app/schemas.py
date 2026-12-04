from pydantic import BaseModel, Field


class SMSRequest(BaseModel):
    message: str = Field(min_length=1)



class SMSResponse(BaseModel):
    message: str
    prediction: str
    spam_probability: float