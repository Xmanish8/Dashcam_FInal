import unittest

from dashcam.gui.state import GuiState, Screen


class GuiStateTests(unittest.TestCase):
    def test_starts_on_home_without_selecting_a_mode(self):
        state = GuiState()

        self.assertIs(state.screen, Screen.HOME)

    def test_selects_each_mode_and_returns_to_expected_screen(self):
        state = GuiState()

        for screen in (Screen.ROAD_FACING, Screen.DRIVE_FACING):
            state.select(screen)
            self.assertIs(state.screen, screen)
            self.assertIs(state.back(), Screen.HOME)
            self.assertIs(state.screen, Screen.HOME)

        state.select(Screen.PARKING)
        self.assertIs(state.back(), Screen.ROAD_FACING)
        self.assertIs(state.screen, Screen.ROAD_FACING)

    def test_home_cannot_be_selected_as_a_feature_mode(self):
        state = GuiState()

        with self.assertRaises(ValueError):
            state.select(Screen.HOME)

        self.assertIs(state.screen, Screen.HOME)


if __name__ == "__main__":
    unittest.main()
