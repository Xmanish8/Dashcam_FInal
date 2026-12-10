"""Translate button and keyboard actions into serialized runtime requests."""

from __future__ import annotations

from ..runtime import ModeRuntime
from .state import GuiState, Screen


class ModeController:
    def __init__(self, runtime: ModeRuntime, state: GuiState) -> None:
        self._runtime = runtime
        self._state = state

    def activate(self, mode: Screen) -> bool:
        accepted = self._runtime.toggle_mode(mode)
        if accepted:
            self._sync_state()
        return accepted

    def press_parking(self) -> bool:
        accepted = self._runtime.toggle_parking()
        if accepted:
            self._sync_state()
        return accepted

    def back(self) -> bool:
        selected = self._runtime.selected_mode
        if selected is Screen.PARKING:
            accepted = self._runtime.toggle_parking()
        else:
            accepted = self._runtime.select(None)
        if accepted:
            self._sync_state()
        return accepted

    def handle_key(self, key: int) -> bool:
        if key in (ord("q"), ord("Q")):
            return False
        if key in (ord("p"), ord("P")):
            self.press_parking()
            return True
        if key == 27:
            if self._runtime.selected_mode is None:
                return False
            self.back()
            return True
        modes = {
            ord("1"): Screen.ROAD_FACING,
            ord("2"): Screen.DRIVE_FACING,
            ord("3"): Screen.PARKING,
        }
        mode = modes.get(key)
        if mode is not None:
            if mode is Screen.PARKING:
                self.press_parking()
            else:
                self.activate(mode)
        return True

    def _sync_state(self) -> None:
        selected = self._runtime.selected_mode
        self._state.show(selected if selected is not None else Screen.HOME)
