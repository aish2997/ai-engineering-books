"""Exercise 1: a quantised copy of the fine-tune. How much quality for how much cost?

Run with `python -m ch14.solutions.ex1_quantised`.
"""

from dataclasses import replace

from common import ScriptedModel, get_model
from evalkit import load_cases

from ..compare_models import DATA, run_model, summary_table
from ..models import FINETUNE, FINETUNE_PROMPT, ModelSpec, extract, gpu_cost, skills_for


class QuantisedSpec(ModelSpec):
    """Scripted stand-in: 4-bit weights run 1.8x faster and lose the spoken-dose skill."""

    def model(self):
        skills = replace(skills_for(FINETUNE.name), spoken_doses=False)
        return get_model(ScriptedModel(lambda prompt, system: extract(prompt, system, skills), name=self.name))


QUANTISED = QuantisedSpec("journa-ft-small-q4", "self-hosted", FINETUNE_PROMPT,
                          gpu_cost(usd_per_hour=1.50, tokens_per_s=4500, utilisation=0.30), 0.10, 250)

if __name__ == "__main__":
    held_out = [c for c in load_cases(DATA / "test.jsonl") if "in-distribution" in c.tags]
    full, small = run_model(FINETUNE, held_out), run_model(QUANTISED, held_out)
    summary_table([full, small])
    lost = full.mean("note_correct") - small.mean("note_correct")
    saved = 1000 * (sum(r.output["cost_usd"] for r in full.results) - sum(r.output["cost_usd"] for r in small.results)) / len(held_out)
    print(f"\nquality lost: {lost:.3f} of notes fully correct; cost saved: ${saved:.3f} per 1,000 notes")
    print(f"extra wrong notes per 1,000: {1000 * lost:.0f}, to save ${saved:.2f}")
