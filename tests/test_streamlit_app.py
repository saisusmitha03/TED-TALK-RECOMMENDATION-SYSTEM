"""
test_streamlit_app.py - Task 12, end-to-end tests of the Streamlit app.

These tests open the real app.py in a hidden "robot browser" (Streamlit's own
AppTest tool), click buttons, type into boxes, and check what appears on screen.
That is how we check the Streamlit <-> recommendation model integration
(Activity 4 of Task 12).

Run everything with:   python -m pytest -v
"""

import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 90   # seconds; the first run builds TF-IDF for all talks

PAGE_HOME = "🏠 Home"
PAGE_SIMILAR = "🔎 Similar to a Talk"
PAGE_PICKS = "🎯 Personal Picks"
PAGE_ABOUT = "ℹ️ How It Works"

MODE_HYBRID = "Hybrid (best of both)"
MODE_CONTENT = "Content-based (talks like the ones I like)"
MODE_COLLAB = "Collaborative (what similar viewers enjoyed)"
MODE_COMPARE = "Compare all three side by side"
WHO_RETURNING = "I'm a returning viewer (I have a user ID)"
WHO_NEW = "I'm new here"


# ---------------------------------------------------------------------------
# Small helpers so the tests read like plain English
# ---------------------------------------------------------------------------
def viewer_ids():
    """The real viewer IDs from your interaction file, as text (what a person would type)."""
    import app as app_module
    return [str(u) for u in app_module.A["user_ids"]]


def start_app():
    """Open the app on the Home page."""
    at = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT)
    at.run()
    return at


def go_to(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    return at


def by_label(widgets, label):
    """Find a widget by the text the user sees next to it."""
    for widget in widgets:
        if widget.label == label:
            return widget
    raise AssertionError(f"No widget labelled {label!r} on this page")


def button(at, label):
    return by_label(at.button, label)


def all_text(at):
    """Everything the page printed, joined into one string, for 'does it say X' checks."""
    parts = [m.value for m in at.markdown]
    parts += [e.value for e in at.error] + [w.value for w in at.warning]
    parts += [s.value for s in at.success] + [i.value for i in at.info]
    parts += [c.value for c in at.caption]
    return "\n".join(str(p) for p in parts)


def choose_topics(at, how_many):
    """Tick the first few interests. The box shows pretty names (AI, Art) but the app stores
    the plain lowercase value (ai, art), so we convert before setting the value."""
    box = by_label(at.multiselect, "Topics you enjoy")
    box.set_value([name.lower() for name in box.options[:how_many]])


def personal_page(mode=MODE_HYBRID, who=WHO_RETURNING):
    at = go_to(start_app(), PAGE_PICKS)
    by_label(at.radio, "How should we choose for you?").set_value(mode)
    by_label(at.radio, "Who is asking?").set_value(who).run()
    return at


# ===========================================================================
# 1. THE APP STARTS AND EVERY PAGE OPENS
# ===========================================================================
class TestPages:
    def test_home_page_loads_without_errors(self):
        at = start_app()
        assert not at.exception
        assert "TED Talks Recommendation System" in all_text(at)

    @pytest.mark.parametrize("page", [PAGE_HOME, PAGE_SIMILAR, PAGE_PICKS, PAGE_ABOUT])
    def test_every_page_opens_cleanly(self, page):
        at = go_to(start_app(), page)
        assert not at.exception, [e.value for e in at.exception]

    def test_home_buttons_jump_to_other_pages(self):
        at = start_app()
        at.button(key="go_picks").click().run()
        assert at.session_state["page"] == PAGE_PICKS
        assert not at.exception

    def test_home_shows_the_task_10_headline_numbers(self):
        text = all_text(start_app())
        assert "0.272" in text and "91.6%" in text

    def test_how_it_works_page_explains_limitations(self):
        text = all_text(go_to(start_app(), PAGE_ABOUT))
        assert "Honest limitations" in text or "Simulated ratings" in text


# ===========================================================================
# 2. SIMILAR TO A TALK
# ===========================================================================
class TestSimilarPage:
    def test_nothing_picked_shows_a_friendly_hint(self):
        at = go_to(start_app(), PAGE_SIMILAR)
        assert any("Pick a talk above" in i.value for i in at.info)

    def test_picking_a_talk_shows_recommendations(self):
        at = go_to(start_app(), PAGE_SIMILAR)
        at.selectbox(key="similar_pick").set_value(0).run()
        assert not at.exception
        assert "You might also enjoy" in [s.value for s in at.subheader]
        assert all_text(at).count('class="tcard"') == 5

    def test_slider_changes_the_number_of_results(self):
        at = go_to(start_app(), PAGE_SIMILAR)
        at.selectbox(key="similar_pick").set_value(0).run()
        by_label(at.slider, "How many recommendations?").set_value(10).run()
        assert all_text(at).count('class="tcard"') == 10

    def test_quick_pick_button_selects_a_talk(self):
        at = go_to(start_app(), PAGE_SIMILAR)
        quick = [b for b in at.button if (b.key or "").startswith("qp_")]
        assert quick, "quick-pick buttons are missing"
        quick[0].click().run()
        assert not at.exception
        assert at.session_state["similar_pick"] is not None
        assert "YOU PICKED" in all_text(at)

    def test_surprise_button_works(self):
        at = go_to(start_app(), PAGE_SIMILAR)
        at.button(key="surprise").click().run()
        assert not at.exception
        assert "YOU PICKED" in all_text(at)


# ===========================================================================
# 3. PERSONAL PICKS - RETURNING VIEWERS (valid and invalid IDs)
# ===========================================================================
class TestReturningViewer:
    def test_valid_viewer_gets_hybrid_picks(self):
        at = personal_page()
        at.text_input(key="user_text").set_value(viewer_ids()[0])
        button(at, "Get my recommendations").click().run()
        assert not at.exception
        assert any("top 5 picks (Hybrid model)" in s.value for s in at.success)
        assert all_text(at).count('class="tcard"') == 5

    def test_sample_viewer_button_fills_the_id_box(self):
        at = personal_page()
        first = viewer_ids()[0]
        at.button(key=f"su_{first}").click().run()
        assert at.text_input(key="user_text").value == first

    def test_unknown_id_shows_a_clear_error(self):
        at = personal_page()
        at.text_input(key="user_text").set_value("9999")
        button(at, "Get my recommendations").click().run()
        assert not at.exception
        assert any("couldn't find a viewer" in e.value for e in at.error)

    @pytest.mark.parametrize("bad_id", ["abc", "-1", "0", "1.5", "!!!", "' OR 1=1 --", "<b>x</b>"])
    def test_strange_ids_never_crash_the_app(self, bad_id):
        if bad_id in viewer_ids():
            pytest.skip("this text happens to be a real viewer ID")
        at = personal_page()
        at.text_input(key="user_text").set_value(bad_id)
        button(at, "Get my recommendations").click().run()
        assert not at.exception
        assert len(at.error) == 1

    def test_empty_id_asks_the_user_to_type_one(self):
        at = personal_page()
        button(at, "Get my recommendations").click().run()
        assert any("enter your user ID" in w.value for w in at.warning)

    def test_spaces_around_the_id_are_ignored(self):
        at = personal_page()
        at.text_input(key="user_text").set_value(f"  {viewer_ids()[1]}  ")
        button(at, "Get my recommendations").click().run()
        assert not at.error and at.success

    @pytest.mark.parametrize("mode", [MODE_HYBRID, MODE_CONTENT, MODE_COLLAB])
    def test_each_single_model_mode_works(self, mode):
        at = personal_page(mode=mode)
        at.text_input(key="user_text").set_value(viewer_ids()[2])
        button(at, "Get my recommendations").click().run()
        assert not at.exception and not at.error
        assert at.success

    def test_compare_mode_shows_three_models(self):
        at = personal_page(mode=MODE_COMPARE)
        at.text_input(key="user_text").set_value(viewer_ids()[2])
        button(at, "Get my recommendations").click().run()
        text = all_text(at)
        assert not at.exception
        assert "Content-based" in text and "Collaborative" in text and "Hybrid" in text

    def test_recommendation_count_follows_the_slider(self):
        at = personal_page()
        by_label(at.slider, "How many recommendations?").set_value(8)
        at.text_input(key="user_text").set_value(viewer_ids()[0])
        button(at, "Get my recommendations").click().run()
        assert all_text(at).count('class="tcard"') == 8

    def test_hybrid_weight_slider_changes_nothing_else_and_does_not_crash(self):
        at = personal_page()
        by_label(at.slider, "Hybrid weight on collaborative side").set_value(1.0)
        at.text_input(key="user_text").set_value(viewer_ids()[0])
        button(at, "Get my recommendations").click().run()
        assert not at.exception and at.success


# ===========================================================================
# 4. PERSONAL PICKS - NEW VIEWERS (interests and ratings)
# ===========================================================================
class TestNewViewer:
    def test_clicking_recommend_with_nothing_chosen_shows_a_warning(self):
        at = personal_page(who=WHO_NEW)
        button(at, "Recommend for me").click().run()
        assert any("at least one interest" in w.value for w in at.warning)
        assert not at.exception

    def test_interests_give_recommendations(self):
        at = personal_page(who=WHO_NEW)
        choose_topics(at, 2)
        button(at, "Recommend for me").click().run()
        assert not at.exception
        assert at.success
        assert any("content side alone" in i.value for i in at.info)

    def test_adding_a_rating_without_choosing_a_talk_warns(self):
        at = personal_page(who=WHO_NEW)
        button(at, "Add").click().run()
        assert any("pick a talk before adding" in w.value for w in at.warning)

    def test_adding_a_rating_then_getting_picks(self):
        at = personal_page(who=WHO_NEW)
        by_label(at.selectbox, "Search a talk by typing its title").set_value(5)
        button(at, "Add").click().run()
        assert len(at.session_state["my_ratings"]) == 1
        button(at, "Recommend for me").click().run()
        assert not at.exception and at.success

    def test_clear_my_ratings_empties_the_list(self):
        at = personal_page(who=WHO_NEW)
        by_label(at.selectbox, "Search a talk by typing its title").set_value(5)
        button(at, "Add").click().run()
        button(at, "Clear my ratings").click().run()
        assert at.session_state["my_ratings"] == {}

    def test_collaborative_with_interests_only_explains_what_it_needs(self):
        at = personal_page(mode=MODE_COLLAB, who=WHO_NEW)
        choose_topics(at, 1)
        button(at, "Recommend for me").click().run()
        assert any("at least one rating" in w.value for w in at.warning)

    def test_compare_mode_for_a_new_viewer(self):
        at = personal_page(mode=MODE_COMPARE, who=WHO_NEW)
        choose_topics(at, 2)
        button(at, "Recommend for me").click().run()
        assert not at.exception


# ===========================================================================
# 5. WHEN THE DATA FILES ARE MISSING
# ===========================================================================
def test_missing_data_files_show_a_friendly_message(tmp_path):
    """Copy only app.py into an empty folder: the app should explain, not crash."""
    lonely_app = tmp_path / "app.py"
    shutil.copy(APP_FILE, lonely_app)
    at = AppTest.from_file(str(lonely_app), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert any("data files are missing" in e.value for e in at.error)
