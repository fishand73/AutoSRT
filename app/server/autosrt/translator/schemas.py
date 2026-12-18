"""Structured Pydantic schemas for Pass 1 (Global Glossary) and Pass 2 (Chunk Translation)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class GlossaryEntry(BaseModel):
    source: str = Field(description="Original character name, place, organization, or proper noun.")
    target: str = Field(description="Consistent translated name/term in target language.")
    category: str = Field(
        default="term",
        description="Category: character, location, organization, title, or term.",
    )
    notes: str = Field(default="", description="Brief disambiguation note (e.g. gender, relationship, tone).")


class GlossaryResult(BaseModel):
    title_guess: str = Field(default="", description="Inferred movie/episode/video title.")
    genre: str = Field(default="", description="Detected genre or domain.")
    synopsis: str = Field(default="", description="Concise global plot synopsis (150-300 chars).")
    tone_guide: str = Field(
        default="",
        description="Dialogue register, honorifics, and colloquial translation style guide.",
    )
    glossary: list[GlossaryEntry] = Field(
        default_factory=list,
        description="Unified character names and proper-noun translation table.",
    )


class TranslatedLine(BaseModel):
    id: int = Field(description="Exact 1-based subtitle cue ID matching the input.")
    text: str = Field(description="Translated subtitle line in target language.")


class ChunkTranslationResult(BaseModel):
    translations: list[TranslatedLine] = Field(
        default_factory=list,
        description="List of translated subtitle items strictly keyed by original cue ID.",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_shapes(cls, data: Any) -> Any:
        # Tolerate bare JSON list [{"id": 1, "text": "..."}] or dict map {"1": "..."} from third-party OpenAI-compatible LLMs
        if isinstance(data, list):
            return {"translations": data}
        if isinstance(data, dict) and "translations" not in data:
            for alt_key in ("items", "lines", "subtitles", "result", "data"):
                if isinstance(data.get(alt_key), list):
                    return {"translations": data[alt_key]}
            if data and all(str(k).isdigit() for k in data.keys()):
                return {
                    "translations": [
                        {"id": int(k), "text": str(v)} for k, v in data.items() if v is not None
                    ]
                }
        return data
