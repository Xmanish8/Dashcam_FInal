"""Screen state and mode transitions for the application shell."""

from enum import Enum


class Screen(Enum):
    HOME = "home"
    ROAD_FACING = "road-facing"
    DRIVE_FACING = "drive-facing"
    PARKING = "parking"


class GuiState:
    def __init__(self) -> None:
        self.screen = Screen.HOME

    def show(self, screen: Screen) -> None:
        self.screen = screen

    def select(self, screen: Screen) -> None:
        if screen is Screen.HOME:
            raise ValueError("Select a feature mode or use back() to return home.")
        self.screen = screen

    def back(self) -> Screen:
        self.screen = (
            Screen.ROAD_FACING
            if self.screen is Screen.PARKING
            else Screen.HOME
        )
        return self.screen
