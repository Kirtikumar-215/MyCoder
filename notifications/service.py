"""Windows desktop notification service with winotify and Qt tray fallback."""

from __future__ import annotations

import os
from typing import Callable

from core.logging_config import get_logger


logger = get_logger("notifications")


class NotificationService:
    """Delivers non-blocking Windows toast notifications with graceful fallback."""

    def __init__(
        self,
        app_id: str = "MY CODER",
        enabled: bool = True,
        tray_fallback: Callable[[str, str], None] | None = None,
    ) -> None:
        self._app_id = app_id
        self._enabled = enabled
        self._tray_fallback = tray_fallback

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def set_tray_fallback(self, callback: Callable[[str, str], None] | None) -> None:
        self._tray_fallback = callback

    def notify(self, title: str, message: str) -> bool:
        """Send a notification. Returns True if dispatched via toast or tray fallback."""
        if not self._enabled:
            logger.debug(f"Notification suppressed (disabled): {title}")
            return False

        if os.name == "nt":
            try:
                from winotify import Notification

                toast = Notification(
                    app_id=self._app_id,
                    title=title[:120],
                    msg=message[:240],
                    duration="short",
                )
                toast.show()
                logger.info(f"Windows toast sent: {title}")
                return True
            except Exception as exc:
                logger.warning(f"winotify toast failed, attempting fallback: {exc}")

        if self._tray_fallback is not None:
            try:
                self._tray_fallback(title, message)
                logger.info(f"Tray notification sent: {title}")
                return True
            except Exception as exc:
                logger.warning(f"Tray notification fallback failed: {exc}")

        return False
