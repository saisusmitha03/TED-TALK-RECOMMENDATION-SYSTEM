"""
test_recommender_logic.py - Task 12, automated tests for the recommendation engine.

What this file checks (Activities 2, 3 and 4 of Task 12):
  A. The data loaded correctly
  B. Helper functions cope with messy input
  C. Content-based recommendations ("Similar to a Talk")
  D. Personal picks: content, collaborative and hybrid
  E. Bad or missing input does not crash anything
  F. The numbers shown on the app match our Task 10 evaluation

Run everything with:   python -m pytest -v
"""

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Project facts. If your data ever changes on purpose, update them here.
# ---------------------------------------------------------------------------
EXPECTED_TALKS = 4005       # talks in the cleaned dataset (Task 1 and Task 3)
EXPECTED_VIEWERS = 24       # simulated viewers (Task 7)
EXPECTED_RATED_TALKS = 24   # talks that have simulated ratings (Task 7)


# ===========================================================================
# A. DATA CHECKS
# ===========================================================================
class TestData:
    def test_all_talks_loaded(self, recsys):
        assert len(recsys.A["talks"]) == EXPECTED_TALKS

    def test_no_duplicate_talk_ids(self, recsys):
        assert recsys.A["talks"]["talk_id"].is_unique

    def test_every_talk_has_a_title(self, recsys):
        titles = recsys.A["talks"]["title"].str.strip()
        assert (titles != "").all()

    def test_viewer_and_rated_talk_counts(self, recsys):
        assert len(recsys.A["user_ids"]) == EXPECTED_VIEWERS
        assert len(recsys.A["rated_ids"]) == EXPECTED_RATED_TALKS

    def test_ratings_are_between_1_and_5(self, recsys):
        ratings = recsys.A["interactions"]["rating"]
        assert ratings.between(1, 5).all()

    def test_every_rated_talk_exists_in_the_talk_list(self, recsys):
        known = set(recsys.A["talks"]["talk_id"])
        assert set(recsys.A["rated_ids"]) <= known

    def test_tfidf_has_one_row_per_talk(self, recsys):
        assert recsys.A["tfidf"].shape[0] == len(recsys.A["talks"])


# ===========================================================================
# B. HELPER FUNCTIONS
# ===========================================================================
class TestHelpers:
    def test_parse_topics_reads_a_normal_topic_string(self, recsys):
        assert recsys.parse_topics("['science', 'brain']") == ["science", "brain"]

    def test_parse_topics_handles_empty_and_odd_values(self, recsys):
        assert recsys.parse_topics("") == []
        assert recsys.parse_topics("nan") == ["nan"]          # no crash, plain text is kept
        assert recsys.parse_topics("[]") == []

    def test_parse_topics_lowercases_and_trims(self, recsys):
        assert recsys.parse_topics("['  Science ', 'AI']") == ["science", "ai"]

    def test_top_indices_skips_nan_and_infinite_scores(self, recsys):
        scores = [0.2, np.nan, 0.9, -np.inf, 0.5]
        assert recsys.top_indices(scores, 5) == [2, 4, 0]

    def test_top_indices_respects_k(self, recsys):
        assert recsys.top_indices([0.1, 0.9, 0.5], 2) == [1, 2]

    def test_esc_blocks_html_injection(self, recsys):
        safe = recsys.esc("<script>alert('hi')</script>")
        assert "<script>" not in safe

    def test_esc_fixes_double_encoded_text_and_dollar_signs(self, recsys):
        assert recsys.esc("Tom &amp; Jerry") == "Tom &amp; Jerry"
        assert "$" not in recsys.esc("Cost: $5")

    def test_pretty_topic_names(self, recsys):
        assert recsys.pretty("tedx") == "TEDx"
        assert recsys.pretty("climate change") == "Climate Change"


# ===========================================================================
# C. SIMILAR TO A TALK (content-based)
# ===========================================================================
class TestSimilarTalks:
    @pytest.mark.parametrize("how_many", [3, 5, 10, 15])
    def test_returns_the_requested_number_of_talks(self, recsys, how_many):
        assert len(recsys.similar_talks(0, how_many)) == how_many

    def test_never_recommends_the_talk_itself(self, recsys):
        for idx in (0, 10, 500, len(recsys.A["talks"]) - 1):
            picked_id = recsys.A["talks"].at[idx, "talk_id"]
            result = recsys.similar_talks(idx, 10)
            assert picked_id not in set(result["talk_id"])

    def test_scores_are_between_0_and_1_and_best_first(self, recsys):
        scores = recsys.similar_talks(25, 10)["score"].tolist()
        assert all(0.0 <= s <= 1.0 for s in scores)
        assert scores == sorted(scores, reverse=True)
        assert scores[0] == pytest.approx(1.0)       # closest talk is shown as 100%

    def test_matches_share_a_topic_with_the_picked_talk(self, recsys):
        """Sense check: a good recommender should return talks on related subjects."""
        talks = recsys.A["talks"]
        picked_topics = set(talks.at[25, "topic_list"]) - recsys.FORMAT_TAGS
        results = recsys.similar_talks(25, 5)
        shared = [bool(picked_topics & set(t)) for t in results["topic_list"]]
        assert any(shared)

    def test_same_input_gives_same_output(self, recsys):
        first = recsys.similar_talks(40, 5)["talk_id"].tolist()
        second = recsys.similar_talks(40, 5)["talk_id"].tolist()
        assert first == second


# ===========================================================================
# D. PERSONAL PICKS (content / collaborative / hybrid)
# ===========================================================================
def _pick(recsys, viewer, mode, n=5, weight=None):
    """Small helper: ask for picks the same way the app does for a returning viewer."""
    ratings = recsys.A["history"][viewer]
    own_row = recsys.A["user_ids"].index(viewer)
    weight = recsys.DEFAULT_HYBRID_WEIGHT if weight is None else weight
    return recsys.personal_recommendations(ratings, [], mode, weight, n, own_row)


class TestPersonalPicks:
    @pytest.mark.parametrize("mode", ["content", "collab", "hybrid"])
    def test_every_model_returns_results_for_every_viewer(self, recsys, mode):
        for viewer in recsys.A["user_ids"]:
            results, _ = _pick(recsys, viewer, mode)
            assert results is not None, f"{mode} gave nothing for viewer {viewer}"
            assert 1 <= len(results) <= 5

    @pytest.mark.parametrize("mode", ["content", "collab", "hybrid"])
    def test_already_rated_talks_are_never_recommended(self, recsys, first_viewer, mode):
        seen = set(recsys.A["history"][first_viewer])
        results, _ = _pick(recsys, first_viewer, mode, n=15)
        assert not (seen & set(results["talk_id"]))

    @pytest.mark.parametrize("mode", ["content", "collab", "hybrid"])
    def test_scores_stay_between_0_and_1(self, recsys, first_viewer, mode):
        results, _ = _pick(recsys, first_viewer, mode, n=10)
        assert results["score"].between(0, 1).all()

    def test_collaborative_only_suggests_talks_that_have_ratings(self, recsys, first_viewer):
        results, _ = _pick(recsys, first_viewer, "collab", n=10)
        assert set(results["talk_id"]) <= set(recsys.A["rated_ids"])

    def test_hybrid_with_weight_0_matches_content_only(self, recsys, first_viewer):
        hybrid, _ = _pick(recsys, first_viewer, "hybrid", weight=0.0)
        content, _ = _pick(recsys, first_viewer, "content")
        assert hybrid["talk_id"].tolist() == content["talk_id"].tolist()

    def test_hybrid_with_weight_1_matches_collaborative_only(self, recsys, first_viewer):
        hybrid, _ = _pick(recsys, first_viewer, "hybrid", weight=1.0)
        collab, _ = _pick(recsys, first_viewer, "collab")
        assert hybrid["talk_id"].tolist() == collab["talk_id"].tolist()

    def test_results_are_ranked_best_first(self, recsys, first_viewer):
        scores = _pick(recsys, first_viewer, "hybrid", n=10)[0]["score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_no_duplicate_talks_in_one_list(self, recsys, first_viewer):
        results, _ = _pick(recsys, first_viewer, "hybrid", n=15)
        assert results["talk_id"].is_unique

    def test_results_are_repeatable(self, recsys, first_viewer):
        a = _pick(recsys, first_viewer, "hybrid")[0]["talk_id"].tolist()
        b = _pick(recsys, first_viewer, "hybrid")[0]["talk_id"].tolist()
        assert a == b

    def test_different_viewers_get_different_lists(self, recsys):
        """Personalisation check: not everybody should get the same top 5."""
        lists = {
            tuple(_pick(recsys, v, "hybrid")[0]["talk_id"])
            for v in recsys.A["user_ids"]
        }
        assert len(lists) > 1

    def test_viewer_is_not_their_own_neighbour(self, recsys, first_viewer):
        """Without the own_row guard, a viewer would match themselves perfectly."""
        ratings = recsys.A["history"][first_viewer]
        own_row = recsys.A["user_ids"].index(first_viewer)
        with_guard = recsys.raw_collab_scores(ratings, own_row)
        without_guard = recsys.raw_collab_scores(ratings, None)
        assert not np.array_equal(with_guard, without_guard, equal_nan=True)


# ===========================================================================
# D2. NEW VIEWERS (interests and fresh ratings)
# ===========================================================================
class TestNewViewers:
    def test_interests_only_gives_content_based_picks(self, recsys):
        results, message = recsys.personal_recommendations({}, ["science", "brain"], "hybrid", 0.4, 5)
        assert results is not None and len(results) == 5
        assert "content side alone" in message           # the app explains why

    def test_picked_interest_words_appear_in_the_results(self, recsys):
        """Pick a real interest from the app's own list; its words should show up in the picks."""
        interest = recsys.A["top_topics"][0]
        results, _ = recsys.personal_recommendations({}, [interest], "content", 0.4, 5)
        assert results is not None and len(results) > 0
        words = interest.lower().split()
        texts = [f"{r['title']} {r['description']} {r['topics']}".lower() for _, r in results.iterrows()]
        assert any(word in text for text in texts for word in words)

    def test_new_viewer_with_one_high_rating_gets_picks(self, recsys):
        talk_id = int(recsys.A["talks"].at[10, "talk_id"])
        results, _ = recsys.personal_recommendations({talk_id: 5}, [], "hybrid", 0.4, 5)
        assert results is not None and talk_id not in set(results["talk_id"])

    def test_interests_plus_ratings_work_together(self, recsys):
        talk_id = int(recsys.A["talks"].at[10, "talk_id"])
        results, _ = recsys.personal_recommendations({talk_id: 5}, ["music"], "hybrid", 0.4, 5)
        assert results is not None and len(results) == 5


# ===========================================================================
# E. BAD OR MISSING INPUT (nothing should crash)
# ===========================================================================
class TestInvalidInput:
    @pytest.mark.parametrize("mode", ["content", "collab", "hybrid"])
    def test_empty_input_returns_a_friendly_message(self, recsys, mode):
        results, message = recsys.personal_recommendations({}, [], mode, 0.4, 5)
        assert results is None
        assert isinstance(message, str) and len(message) > 10

    def test_collaborative_needs_ratings_not_just_interests(self, recsys):
        results, message = recsys.personal_recommendations({}, ["science"], "collab", 0.4, 5)
        assert results is None and "at least one rating" in message

    def test_low_ratings_alone_do_not_count_as_likes_for_content(self, recsys):
        talk_id = int(recsys.A["talks"].at[10, "talk_id"])
        results, message = recsys.personal_recommendations({talk_id: 1}, [], "content", 0.4, 5)
        assert results is None and "rated 4 or 5" in message

    def test_unknown_talk_ids_are_ignored_not_fatal(self, recsys):
        ratings = {99999999: 5, int(recsys.A["talks"].at[3, "talk_id"]): 5}
        results, _ = recsys.personal_recommendations(ratings, [], "hybrid", 0.4, 5)
        assert results is not None

    def test_interest_words_the_model_has_never_seen(self, recsys):
        results, message = recsys.personal_recommendations({}, ["zzzqqq"], "content", 0.4, 5)
        assert results is None and message

    def test_asking_for_more_talks_than_exist_does_not_crash(self, recsys):
        results, _ = recsys.personal_recommendations({}, ["science"], "content", 0.4, 10_000)
        assert results is not None and len(results) <= len(recsys.A["talks"])

    def test_talk_card_survives_missing_url_and_description(self, recsys):
        row = recsys.A["talks"].iloc[0].copy()
        row["url"] = ""
        row["description"] = ""
        row["score"] = 0.5
        html = recsys.talk_card(row, 1)
        assert "No description available." in html and "Watch on TED" not in html

    def test_talk_card_clamps_out_of_range_scores(self, recsys):
        row = recsys.A["talks"].iloc[0].copy()
        row["score"] = 7.5
        assert "Match: 100%" in recsys.talk_card(row, 1)
        row["score"] = -3
        assert "Match: 0%" in recsys.talk_card(row, 1)


# ===========================================================================
# F. THE NUMBERS ON SCREEN MATCH OUR TASK 10 EVALUATION
# ===========================================================================
class TestReportedResults:
    def test_hybrid_is_marked_best_and_beats_every_other_model(self, recsys):
        rows = recsys.RESULTS[5]
        best = next(r for r in rows if r.get("best"))
        assert best["short"] == "Hybrid"
        assert all(best["p"] > r["p"] for r in rows if r is not best)

    def test_hybrid_beats_random_at_both_k_values(self, recsys):
        for k in (3, 5):
            hybrid = next(r for r in recsys.RESULTS[k] if r["short"] == "Hybrid")
            random_row = next(r for r in recsys.RESULTS[k] if r["short"] == "Random")
            assert hybrid["p"] > random_row["p"]

    def test_task_10_headline_numbers(self, recsys):
        hybrid = next(r for r in recsys.RESULTS[5] if r["short"] == "Hybrid")
        assert (hybrid["p"], hybrid["r"], hybrid["h"]) == (0.272, 0.679, 0.916)

    def test_final_weight_is_the_best_in_the_experiment(self, recsys):
        sweep = recsys.WEIGHT_SWEEP
        best_row = sweep.loc[sweep["Precision@5"].idxmax()]
        assert best_row["Collaborative weight"] == recsys.DEFAULT_HYBRID_WEIGHT == 0.4

    def test_precision_never_exceeds_the_theoretical_maximum(self, recsys):
        """Two hidden talks and five picks means the best possible Precision@5 is 0.40."""
        assert all(r["p"] <= 0.40 for r in recsys.RESULTS[5])
