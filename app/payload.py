from typing import Optional
from pydantic import BaseModel


class PayLoad(BaseModel):
    context: Optional[str] = None
    question: str
    threadId: str
    userId: str