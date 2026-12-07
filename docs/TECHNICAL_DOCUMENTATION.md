# Technical Documentation: TED Talks Recommendation System

## 1. Purpose
Recommend TED talks to a viewer using content similarity, viewer-to-viewer similarity, or a blend of both.

## 2. Architecture
```
CSV files --> build_assets() --> in-memory models --> recommendation functions --> Streamlit pages
(talks, ratings)  (cached once)   (TF-IDF, rating matrix)  (similar_talks, personal_recommendations)
```
Everything lives in `app.py`. `build_assets()` is cached with `st.cache_resource`, so the models are built once
and shared by every visitor.

## 3. Data
| File | Content | Columns used |
|------|---------|--------------|
| `data/processed/ted_talks_app.csv` | 4,005 cleaned talks | talk_id, title, description, topics, event, url, speaker_1, all_speakers, views |
| `data/interaction/user_interactions.csv` | Simulated ratings (Task 7) | user_id, talk_id, rating |

The full cleaned dataset is much larger because it carries transcripts. The app never reads those columns,
so a slim copy is deployed.

## 4. Models
**Content-based.** Text = title + description + tags. `TfidfVectorizer(stop_words="english")`, then cosine similarity.
For a viewer, scores are averaged over every talk they rated 4 or more, and over any interests they chose.

**Collaborative.** User x talk rating matrix (missing = 0). Cosine similarity finds the 10 nearest viewers
(never the viewer themselves). A talk's predicted rating is the similarity-weighted average of the neighbours' ratings.

**Hybrid.** Content scores are scaled so the best unseen talk = 1; collaborative scores are predicted rating / 5.
The candidate pool is the top 20 from each model. Final score = 0.4 x collaborative + 0.6 x content.
Talks the viewer already rated are removed.

## 5. Key settings
| Setting | Value | Reason |
|---------|-------|--------|
| LIKE_THRESHOLD | 4 | A rating of 4 or 5 counts as "liked" |
| NEIGHBOURS | 10 | Similar viewers consulted |
| POOL_SIZE | 20 | Candidates taken from each model before blending |
| DEFAULT_HYBRID_WEIGHT | 0.4 | Best Precision@5 and Recall@5 in the Task 10 weight experiment |

## 6. Evaluation (Task 10)
For every viewer with at least 3 liked talks, 2 liked talks were hidden and each model had to find them.
This was repeated on 30 random splits. Hybrid reached Precision@5 = 0.272, about 2.4 times the random baseline (0.111).

## 7. Handling of bad input
| Situation | Behaviour |
|-----------|-----------|
| Unknown or malformed user ID | Clear error message with an example ID |
| Empty ID or nothing chosen | Warning asking for input |
| Collaborative mode without ratings | Message explaining it needs at least one rating |
| Interest words the model has never seen | Message instead of random picks |
| Missing data files | App shows which files are missing and stops safely |
| HTML characters in talk text | Escaped before display |

## 8. Testing (Task 12)
- `tests/test_recommender_logic.py`: data checks, helpers, all three models, invalid input, reported results.
- `tests/test_streamlit_app.py`: Streamlit AppTest clicks through every page and input path.
- `notebooks/12_testing.ipynb`: notebook that runs the tests and shows example recommendations.
- `docs/MANUAL_TEST_LOG.md`: 20 manual test cases with different users and inputs.
- Bug found and fixed: a talk with an empty topic list showed a "[]" topic pill.
- Usability improvements: a help tip on the user-ID box, and an unknown-ID message that points to the sample buttons (`tests/test_usability.py`).

## 9. Deployment
Planned for Streamlit Community Cloud after the mentor's review (not deployed yet). Main file: `app.py`. Packages: `requirements.txt`.

## 10. Limitations and future work
Simulated ratings; only 24 rated talks; no real cold-start solution; text-only understanding.
Future work: collect real feedback, rate more talks, use sentence embeddings, add real user accounts.
