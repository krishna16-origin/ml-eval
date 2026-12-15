"""
ApiCredential: one row per external provider (OpenAI, Anthropic, ...) whose
API key the user has saved in Settings. The key itself is stored encrypted
(see app/core/security.py) - only a masked preview ever leaves the server.
"""
import datetime

from sqlalchemy import Column, String, DateTime

from app.database import Base


class ApiCredential(Base):
    __tablename__ = "api_credentials"

    provider = Column(String, primary_key=True)  # "openai" | "anthropic" | ...
    encrypted_key = Column(String, nullable=False)
    masked_key = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "masked_key": self.masked_key,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
