from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from arbiter.api.chat import router as chat_router
from arbiter.api.messages import router as messages_router
from arbiter.config import get_settings
from arbiter.persistence.store import StateStore
from arbiter.router.arbiter import Arbiter
from arbiter.state import RateLimitState

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle handler."""
    settings = get_settings()

    # Load or initialize state
    state_store = StateStore(settings.state_file_path)
    state = await state_store.load()

    if state is None:
        logger.info("Initializing new rate limit state")
        state = RateLimitState()
    else:
        logger.info(f"Loaded persisted state: {state.provider_state.value}")

    # Create arbiter
    arbiter = Arbiter(state)

    # Store in app state
    app.state.arbiter = arbiter
    app.state.rate_limit_state = state
    app.state.state_store = state_store

    # Start recovery watcher
    recovery_task = asyncio.create_task(arbiter.start_recovery_watcher())
    logger.info("Started recovery watcher task")

    try:
        yield
    finally:
        # Cleanup
        logger.info("Shutting down...")
        recovery_task.cancel()
        try:
            await recovery_task
        except asyncio.CancelledError:
            pass

        # Save final state
        await state_store.save(state)
        logger.info("State saved on shutdown")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Auto Arbiter",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Include routers
    app.include_router(chat_router)
    app.include_router(messages_router)

    return app


def main():
    """Main entrypoint."""
    settings = get_settings()

    logger.info(
        f"Starting Auto Arbiter on {settings.listen_host}:{settings.listen_port}"
    )
    logger.info(f"Anthropic model: {settings.anthropic_model}")
    logger.info(f"OpenRouter model: {settings.openrouter_model}")

    uvicorn.run(
        "arbiter.main:create_app",
        host=settings.listen_host,
        port=settings.listen_port,
        factory=True,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
