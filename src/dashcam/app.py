"""Application entry point for the ADAS GUI shell."""

from .gui.shell import AdasGuiShell


def main() -> None:
    AdasGuiShell().run()


if __name__ == "__main__":
    main()
