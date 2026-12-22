"""Estimate what a round of human review costs and how long it takes.

    python -m ch07.cost
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReviewPlan:
    name: str
    cases: int
    minutes_per_case: float
    hourly_rate: float
    reviewers_per_case: float = 1.0  # 2.0 = every case double-labelled; 1.2 = 20% overlap
    disagreement_rate: float = 0.0  # share of double-labelled cases needing adjudication
    adjudication_minutes: float = 5.0
    adjudicator_rate: float = 0.0
    setup_hours: float = 0.0  # writing the guideline, a calibration session
    hours_per_reviewer_per_week: float = 4.0
    reviewers: int = 2

    @property
    def label_hours(self) -> float:
        return self.cases * self.reviewers_per_case * self.minutes_per_case / 60

    @property
    def adjudication_hours(self) -> float:
        double_labelled = self.cases * min(self.reviewers_per_case - 1, 1)
        return max(double_labelled, 0) * self.disagreement_rate * self.adjudication_minutes / 60

    @property
    def cost(self) -> float:
        reviewer_hours = self.label_hours + self.setup_hours * self.reviewers
        return reviewer_hours * self.hourly_rate + self.adjudication_hours * (self.adjudicator_rate or self.hourly_rate)

    @property
    def weeks(self) -> float:
        return self.label_hours / (self.reviewers * self.hours_per_reviewer_per_week)


def print_plan(p: ReviewPlan) -> None:
    labels = p.cases * p.reviewers_per_case
    print(p.name)
    print(f"  labels to collect   {labels:,.0f}  ({p.cases} cases x {p.reviewers_per_case:g} reviewers)")
    print(f"  labelling time      {p.label_hours:.1f} h  ({p.minutes_per_case:g} min each)")
    print(f"  adjudication time   {p.adjudication_hours:.1f} h")
    print(f"  cost                ${p.cost:,.0f}  (${p.cost / labels:.2f} per label)")
    print(f"  calendar time       {p.weeks:.1f} weeks at {p.hours_per_reviewer_per_week:g} h per reviewer per week\n")


PLANS = [
    ReviewPlan("Lexa round 1: 80 answers, two lawyers, all double-labelled", cases=80, minutes_per_case=3,
               hourly_rate=200, reviewers_per_case=2, disagreement_rate=23 / 80, adjudicator_rate=300, setup_hours=1),
    ReviewPlan("Lexa round 2: same 80 answers, rewritten guideline", cases=80, minutes_per_case=2,
               hourly_rate=200, reviewers_per_case=2, disagreement_rate=8 / 80, adjudicator_rate=300, setup_hours=1),
    ReviewPlan("Lexa ongoing: 60 a week, 20% double-labelled", cases=60, minutes_per_case=2,
               hourly_rate=200, reviewers_per_case=1.2, disagreement_rate=0.10, adjudicator_rate=300),
    ReviewPlan("Same task at 8 minutes a case (no review tool, full contract open)", cases=80, minutes_per_case=8,
               hourly_rate=200, reviewers_per_case=2, disagreement_rate=23 / 80, adjudicator_rate=300, setup_hours=1),
]


def main() -> None:
    for plan in PLANS:
        print_plan(plan)


if __name__ == "__main__":
    main()
