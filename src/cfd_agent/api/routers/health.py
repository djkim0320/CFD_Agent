"""Health endpoints for the scaffold API."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/healthz")
def healthcheck() -> dict[str, str]:
    """Return a simple process health status."""
    return {"status": "ok"}
