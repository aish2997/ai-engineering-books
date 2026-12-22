"""Exercise 3: plan a review of Journa's clinical notes.

    python -m ch07.solutions.ex3_journa_cost
"""

from ch07.cost import ReviewPlan, print_plan

common = dict(cases=300, hourly_rate=150, disagreement_rate=0.15, adjudicator_rate=220,
              setup_hours=2, hours_per_reviewer_per_week=3, reviewers=2)

print_plan(ReviewPlan("Journa: 300 notes, 4 min each, every note double-labelled", minutes_per_case=4, reviewers_per_case=2, **common))
print_plan(ReviewPlan("Journa: 300 notes, 4 min each, 20% double-labelled", minutes_per_case=4, reviewers_per_case=1.2, **common))
print_plan(ReviewPlan("Journa: 300 notes, 90 s each (transcript and record side by side), 20% double-labelled",
                      minutes_per_case=1.5, reviewers_per_case=1.2, **common))
