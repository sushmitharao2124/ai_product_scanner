from pydantic import BaseModel, Field
from typing import Optional, List


class WhatsAppMediaObject(BaseModel):
    id: str
    mime_type: str
    sha256: str


class WhatsAppTextObject(BaseModel):
    body: str


class WhatsAppMessage(BaseModel):
    id: str
    from_number: str = Field(alias="from")
    timestamp: str
    type: str
    image: Optional[WhatsAppMediaObject] = None
    text: Optional[WhatsAppTextObject] = None

    model_config = {"populate_by_name": True}


class WhatsAppContact(BaseModel):
    profile: dict
    wa_id: str


class WhatsAppValue(BaseModel):
    messaging_product: str
    metadata: dict
    contacts: Optional[List[WhatsAppContact]] = None
    messages: Optional[List[WhatsAppMessage]] = None


class WhatsAppChange(BaseModel):
    value: WhatsAppValue
    field: str


class WhatsAppEntry(BaseModel):
    id: str
    changes: List[WhatsAppChange]


class WhatsAppWebhookPayload(BaseModel):
    object: str
    entry: List[WhatsAppEntry]
