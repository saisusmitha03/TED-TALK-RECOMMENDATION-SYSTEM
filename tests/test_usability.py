"""
test_usability.py - Task 12, Activity 5 (improve usability).

Two small improvements made after manual testing:
  1. The user-ID box now has a help (?) tip that shows example IDs.
  2. The "unknown ID" error now also points to the sample buttons.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def open_personal_picks():
    at = AppTest.from_file(APP_FILE, default_timeout=90)
    at.run()
    at.sidebar.radio(key="page").set_value("🎯 Personal Picks").run()
    return at


def test_user_id_box_has_a_help_tip():
    at = open_personal_picks()
    assert "Every viewer has an ID" in (at.text_input(key="user_text").help or "")


def test_unknown_id_error_points_to_the_sample_buttons():
    at = open_personal_picks()
    at.text_input(key="user_text").set_value("9999")
    next(b for b in at.button if b.label == "Get my recommendations").click().run()
    assert not at.exception
    assert any("couldn't find a viewer" in e.value and "sample buttons" in e.value for e in at.error)
