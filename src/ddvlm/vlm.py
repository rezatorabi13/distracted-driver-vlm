"""Gemini VLM client: schema-constrained outputs, validation, retries, rate limiting and a disk cache."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from enum import Enum

from pydantic import BaseModel, Field, ValidationError

from .config import CACHE_DIR, CLASSES, GEMINI_MODEL, MIN_SECONDS_BETWEEN_CALLS, SAFE

Activity = Enum("Activity", {a: a for a in CLASSES.values()}, type=str)


class DriverAssessment(BaseModel):
    activity: Activity
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="One short sentence of visual evidence.")


class VideoSegment(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    activity: Activity


class VideoAnalysis(BaseModel):
    segments: list[VideoSegment]


_ACTIVITY_GUIDE = """Activities ("right"/"left" = the driver's own hand):
- safe_driving: both hands on the wheel, eyes on the road
- texting_right / texting_left: typing on a phone
- phone_right / phone_left: holding a phone to the ear
- operating_radio: hand on the radio or dashboard controls
- drinking: drinking from a cup or bottle
- reaching_behind: turning or reaching to the back seat
- hair_and_makeup: touching hair or face, applying makeup
- talking_to_passenger: looking at or talking to the passenger"""

# v2 adds the camera geometry; error analysis of v1 showed systematic left/right hand swaps.
_GEOMETRY = """Camera geometry: the camera sits on the passenger seat side and sees the driver's right
side; the front of the car is towards the right of the image. The driver's RIGHT hand and ear are the
ones nearest the camera (foreground). The LEFT hand and ear are on the far side of the body, next to the
side window and the steering wheel; a phone at the left ear is largely hidden behind the head with the
left elbow raised."""

IMAGE_PROMPTS = {
    "v1": f"""You are a driver-safety analyst. The image comes from a cabin camera on the passenger
side, facing the driver. Classify the driver's activity.

{_ACTIVITY_GUIDE}

confidence: probability (0-1) that your activity label is correct.""",
    "v2": f"""You are a driver-safety analyst. The image comes from a cabin camera, facing the driver.

{_GEOMETRY}

Classify the driver's activity. Decide which hand is involved from its position relative to the
camera, not from its position in the image.

{_ACTIVITY_GUIDE}

confidence: probability (0-1) that your activity label is correct.""",
}
DEFAULT_PROMPT = "v2"

VIDEO_PROMPT = f"""This clip comes from a cabin camera, facing the driver.

{_GEOMETRY}

Partition the whole clip into consecutive, non-overlapping segments by driver activity,
covering it from 0 s to the end. Times are seconds from the start of the clip.

{_ACTIVITY_GUIDE}"""


@dataclass
class CallResult:
    output: dict | None
    latency_s: float | None
    input_tokens: int
    output_tokens: int
    error: str | None = None
    cached: bool = False


def p_distracted(activity: str, confidence: float) -> float:
    """Collapse a 10-class answer + self-reported confidence into P(distracted)."""
    return 1.0 - confidence if activity == SAFE else confidence


class QuotaExhausted(RuntimeError):
    pass


class GeminiVLM:
    def __init__(self, model: str = GEMINI_MODEL, api_key: str | None = None,
                 min_interval_s: float = MIN_SECONDS_BETWEEN_CALLS, max_retries: int = 4):
        from google import genai
        from google.genai import types

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        self._types = types
        self._client = genai.Client(api_key=key)
        self.model = model
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last_call = 0.0
        self.cache_dir = CACHE_DIR / "vlm" / model
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def classify_image(self, image: bytes, prompt: str = DEFAULT_PROMPT, mime_type: str = "image/jpeg") -> CallResult:
        return self._generate(image, mime_type, IMAGE_PROMPTS[prompt], DriverAssessment)

    def segment_video(self, video: bytes, mime_type: str = "video/mp4") -> CallResult:
        return self._generate(video, mime_type, VIDEO_PROMPT, VideoAnalysis)

    def _generate(self, media: bytes, mime_type: str, prompt: str, schema: type[BaseModel]) -> CallResult:
        # cache key covers everything that determines the answer: model, prompt, schema, media
        fingerprint = f"{self.model}|{prompt}|{json.dumps(schema.model_json_schema(), sort_keys=True)}|"
        key = hashlib.sha256(fingerprint.encode() + media).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            return CallResult(**{**json.loads(cache_file.read_text()), "cached": True})

        t = self._types
        config = t.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                         response_schema=schema)
        contents = [t.Part.from_bytes(data=media, mime_type=mime_type), prompt]

        last_error = None
        for attempt in range(self.max_retries):
            self._throttle()
            start = time.perf_counter()
            try:
                response = self._client.models.generate_content(model=self.model, contents=contents,
                                                                config=config)
            except Exception as e:  # SDK raises APIError subclasses; network errors surface as others
                last_error = str(e)
                code = getattr(e, "code", None)
                if code == 429 and "per day" in last_error.lower():
                    raise QuotaExhausted(last_error) from e
                if code is not None and code not in (429, 500, 502, 503, 504):
                    break  # non-retryable (bad request, auth, ...)
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            latency = time.perf_counter() - start
            usage = response.usage_metadata
            try:
                output = schema.model_validate_json(response.text).model_dump(mode="json")
                error = None
            except (ValidationError, TypeError) as e:
                output, error = None, f"invalid output: {e}"
            result = CallResult(output, latency, usage.prompt_token_count or 0,
                                usage.candidates_token_count or 0, error)
            if output is not None:
                cache_file.write_text(json.dumps(asdict(result) | {"cached": False}))
            return result
        return CallResult(None, None, 0, 0, error=last_error)

    def _throttle(self):
        wait = self.min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()
