from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit_app as dashboard


def main() -> None:
    dashboard.render_model_insights_page()


if __name__ == "__main__":
    main()
