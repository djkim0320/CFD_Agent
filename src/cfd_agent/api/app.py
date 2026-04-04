"""FastAPI application factory for the scaffold."""

from fastapi import FastAPI

from cfd_agent.api.routers.experiments import router as experiments_router
from cfd_agent.api.routers.health import router as health_router
from cfd_agent.orchestration import AnalysisOrchestrator, build_default_orchestrator
from cfd_agent.settings import AppSettings, get_settings


def create_app(
    *,
    settings: AppSettings | None = None,
    orchestrator: AnalysisOrchestrator | None = None,
) -> FastAPI:
    """Create a FastAPI application with local-default orchestration dependencies."""
    resolved_settings = settings or get_settings()
    application = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        description="Scaffold API for a multi-fidelity aerodynamic analysis framework.",
    )
    application.state.orchestrator = orchestrator or build_default_orchestrator(settings=resolved_settings)
    application.include_router(health_router)
    application.include_router(experiments_router)
    return application


app = create_app()
