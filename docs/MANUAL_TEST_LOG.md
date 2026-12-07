# Manual Test Log: TED Talks Recommendation System

Tester: Mutyala Sai Susmitha  |  Date: 07 December 2026  |  App tested: local / deployed link

Fill the last column with PASS or FAIL. Real viewer IDs in your data: 1, 2, 3

| #  | User / scenario              | What I did                                                       | Expected result                                          | Result |
|----|------------------------------|------------------------------------------------------------------|----------------------------------------------------------|--------|
| 1  | Any visitor                  | Open the app                                                     | Home page loads, no error, stats and charts visible      | PASS |
| 2  | Any visitor                  | Click each of the 4 sidebar pages                                | Every page opens without error                           | PASS |
| 3  | Visitor browsing             | Similar to a Talk: pick a talk from the list                     | 5 similar talks appear, the picked talk is not among them| PASS |
| 4  | Visitor browsing             | Click a quick-pick button, then "Surprise me"                    | A talk is selected and matches appear                    | PASS |
| 5  | Visitor browsing             | Move "How many recommendations" to 10                            | Exactly 10 talks appear                                  | PASS |
| 6  | Returning viewer 1       | Personal Picks, Hybrid, enter 1, Get my recommendations      | 5 picks, none already rated by that viewer               | PASS |
| 7  | Returning viewer 2       | Same steps with Content-based, ID 2                          | 5 picks shown, different from test 6                     | PASS |
| 8  | Returning viewer 3       | Same steps with Collaborative, ID 3                          | Picks shown, all from the rated talks                    | PASS |
| 9  | Returning viewer             | Choose "Compare all three side by side"                          | Three columns: Content, Collaborative, Hybrid            | PASS |
| 10 | Returning viewer             | Type an ID that does not exist (9999)                            | Clear error message, no crash                            | PASS |
| 11 | Returning viewer             | Type letters and symbols (abc, !!!)                              | Clear error message, no crash                            | PASS |
| 12 | Returning viewer             | Leave the ID empty and click the button                          | Warning asking for the ID                                | PASS |
| 13 | New viewer: science lover    | I'm new here, pick Science and Brain, Recommend for me           | Picks about science, note that content side is used      | PASS |
| 14 | New viewer: rates talks      | Search a talk, rate it 5, click Add, then Recommend for me       | Rated talk shows under "Your ratings", picks appear      | PASS |
| 15 | New viewer: nothing chosen   | Click Recommend for me with no interests and no ratings          | Warning asking for an interest or a rating               | PASS |
| 16 | New viewer                   | Click Add without picking a talk                                 | Warning asking to pick a talk first                      | PASS |
| 17 | New viewer                   | Add a rating, then click Clear my ratings                        | Ratings list becomes empty                               | PASS |
| 18 | Hybrid weight                | Advanced settings, move weight to 0 and then to 1                | Picks change, no crash                                   | PASS |
| 19 | Phone user                   | Open the deployed link on a phone (after deployment; write PENDING for now)                                | Page readable, buttons usable                            | PENDING |
| 20 | How It Works                 | Read the page                                                    | Results table and limitations are shown                  | PASS |

## Bugs found and fixed
| Bug | Where | Fix |
|-----|-------|-----|
| A talk with an empty topic list showed a "[]" topic pill | `parse_topics` in app.py | Brackets are stripped before the topics are read |
| Users did not know what a user ID looks like | Personal Picks page | Help tip with example IDs on the ID box |
| Unknown-ID message did not say what to do next | Personal Picks page | Message now points to the sample buttons |
