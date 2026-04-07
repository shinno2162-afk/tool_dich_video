"""
Video Translator Pro - Entry point.
Run: python main.py
Package: pyinstaller build.spec
"""
import sys
import os
import logging

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)

# Add app dir to path (needed when frozen by PyInstaller)
if getattr(sys, 'frozen', False):
    app_dir = sys._MEIPASS
else:
    app_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, app_dir)


def main():
    # Check Python version
    if sys.version_info < (3, 10):
        print("Python 3.10+ required!")
        sys.exit(1)

    import customtkinter as ctk
    from ui.app import App

    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()