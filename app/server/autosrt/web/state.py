"""Shared application service registry bound to FastAPI app.state."""

from __future__ import annotations

from dataclasses import dataclass

from ..asr import AsrEngineManager, ModelManager
from ..config import ConfigManager, RuntimePaths
from ..db import Database
from ..watcher import DirectoryScanner, WatchdogService
from ..worker import EventBroadcaster, TaskWorkerManager


@dataclass
class AppServices:
    paths: RuntimePaths
    config_manager: ConfigManager
    db: Database
    asr_manager: AsrEngineManager
    model_manager: ModelManager
    broadcaster: EventBroadcaster
    scanner: DirectoryScanner
    worker: TaskWorkerManager
    watcher: WatchdogService


def build_services(paths: RuntimePaths | None = None) -> AppServices:
    rt_paths = paths or RuntimePaths()
    config_manager = ConfigManager(rt_paths)
    db = Database(rt_paths.db_path)
    asr_manager = AsrEngineManager(rt_paths.models_dir)
    model_manager = ModelManager(rt_paths.models_dir)
    broadcaster = EventBroadcaster()
    scanner = DirectoryScanner(db)
    worker = TaskWorkerManager(config_manager, db, asr_manager, broadcaster)
    watcher = WatchdogService(
        config_manager,
        scanner,
        worker.enqueue,
        on_event=broadcaster.publish,
    )

    def _on_cfg_change(_cfg) -> None:
        watcher.reload()

    config_manager.on_change(_on_cfg_change)

    return AppServices(
        paths=rt_paths,
        config_manager=config_manager,
        db=db,
        asr_manager=asr_manager,
        model_manager=model_manager,
        broadcaster=broadcaster,
        scanner=scanner,
        worker=worker,
        watcher=watcher,
    )
