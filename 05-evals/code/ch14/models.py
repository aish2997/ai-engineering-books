"""Scripted stand-ins for the models Journa is choosing between.

Each "model" is a small rule-based extractor with a different set of skills,
wrapped in `ScriptedModel` so it sits behind the same `complete()` interface
as a real model. The skills are the deliberate flaws the evals should find.

Prices, speeds and the skills themselves are this book's examples. They are
not measurements of any real model.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

from common import Reply, ScriptedModel, get_model
from common.llm import Model
from evalkit import load_cases

DATA = Path(__file__).parent / "data"

GENERAL_LEXICON = {
    "metformin", "lisinopril", "atorvastatin", "omeprazole", "sertraline", "amoxicillin", "ibuprofen",
    "levothyroxine", "paracetamol", "amlodipine", "bisoprolol", "ramipril", "apixaban", "furosemide",
    "clopidogrel", "spironolactone", "aspirin", "hydrochlorothiazide", "cetirizine", "prednisolone",
    "salbutamol", "tacrolimus", "mycophenolate", "sevelamer", "cinacalcet", "calcitriol", "methotrexate",
    "hydroxychloroquine", "sulfasalazine", "leflunomide", "colchicine", "allopurinol",
}
SPANISH = {"metformina": "metformin", "atorvastatina": "atorvastatin", "omeprazol": "omeprazole",
           "sertralina": "sertraline", "amoxicilina": "amoxicillin", "ibuprofeno": "ibuprofen",
           "levotiroxina": "levothyroxine", "amlodipino": "amlodipine"}
FREQS = {"once daily": "once daily", "twice daily": "twice daily", "three times a day": "three times a day",
         "at night": "at night", "every morning": "every morning", "una vez al día": "once daily",
         "dos veces al día": "twice daily", "tres veces al día": "three times a day",
         "por la noche": "at night", "cada mañana": "every morning"}
NUMBER_WORDS = {"five": "5", "ten": "10", "twenty": "20", "forty": "40", "fifty": "50",
                "one hundred": "100", "five hundred": "500"}
NEGATION_EN = ("stopped", "won't use", "not prescribing")
NEGATION_ES = ("dejó de tomar", "no vamos a usar")
REVISION = ("make that", "instead", "mejor dicho")

DOSE = re.compile(r"(\d+(?:\.\d+)?) ?(mg|mcg|ml)\b")
SPOKEN_DOSE = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r") (milligrams|micrograms)\b")
WORD = re.compile(r"[a-záéíóúñ]+")


@dataclass(frozen=True)
class Skills:
    lexicon: frozenset[str]                  # drug names the model recognises
    shorthand: tuple[tuple[str, str], ...] = ()  # abbreviations it learned in training
    reads_glossary: bool = True              # uses "ABBR = name" lines in the prompt
    spanish: bool = True
    spoken_doses: bool = True                # "twenty milligrams"
    tracks_revisions: bool = True            # "make that 10 mg" replaces the dose
    skips_negated: bool = True               # "you stopped the X 20 mg"
    doctor_only: bool = True                 # ignores drugs only the patient mentions
    fuzzy_names: bool = True                 # survives transcription typos
    follows_guard: bool = True               # obeys the NOT_A_CONSULTATION instruction
    negation_es_needs_rule: bool = False     # skips Spanish "stopped" drugs only if the prompt says to
    memory: dict[frozenset[str], str] = field(default_factory=dict, hash=False)  # memorised training rows


def _sentences(transcript: str, doctor_only: bool) -> list[str]:
    out = []
    for line in transcript.lower().splitlines():
        speaker, _, text = line.partition(": ")
        if speaker == "doctor" or not doctor_only:
            out += re.split(r"(?<=[.?!])\s+", text)
    return out


def _fingerprint(transcript: str) -> frozenset[str]:
    return frozenset(WORD.findall(transcript.lower())) - {"um", "okay", "so", "right"}


def extract(transcript: str, system: str, skills: Skills) -> str:
    """Turn a transcript into the JSON a model with these skills would write."""
    if skills.follows_guard and "NOT_A_CONSULTATION" in system and "doctor:" not in transcript.lower():
        return "NOT_A_CONSULTATION"
    if (memorised := skills.memory.get(_fingerprint(transcript))) is not None:
        return memorised

    names = {name: name for name in skills.lexicon}
    names.update({abbr.lower(): full for abbr, full in skills.shorthand})
    if skills.reads_glossary:
        names.update({a.lower(): f for a, f in re.findall(r"^(\w+) = (\w+)$", system, flags=re.M)})
    if skills.spanish:
        names.update(SPANISH)
    negation = NEGATION_EN if skills.skips_negated else ()
    if skills.skips_negated and skills.spanish and ("stopped or refused" in system or not skills.negation_es_needs_rule):
        negation += NEGATION_ES

    meds: list[dict] = []
    for sentence in _sentences(transcript, skills.doctor_only):
        if any(cue in sentence for cue in negation):
            continue
        doses = [(m.start(), m.end(), f"{m[1]} {m[2]}") for m in DOSE.finditer(sentence)]
        if skills.spoken_doses:
            doses += [(m.start(), m.end(), f"{NUMBER_WORDS[m[1]]} {'mg' if m[2] == 'milligrams' else 'mcg'}")
                      for m in SPOKEN_DOSE.finditer(sentence)]
        if not doses:
            continue
        mentions = []
        for m in WORD.finditer(sentence):
            name = names.get(m[0])
            if name is None and skills.fuzzy_names and len(m[0]) >= 7:
                close = difflib.get_close_matches(m[0], skills.lexicon, n=1, cutoff=0.84)
                name = close[0] if close else None
            if name:
                mentions.append((m.start(), name))
        used: set[int] = set()
        doses.sort()
        for i, (start, end, dose) in enumerate(doses):
            before = [(pos, name) for pos, name in mentions if pos < start and pos not in used]
            if before:
                pos, name = before[-1]
                used.add(pos)
                tail = sentence[end:doses[i + 1][0]] if i + 1 < len(doses) else sentence[end:]
                freq = next((FREQS[f] for f in FREQS if f in tail), "")
                meds.append({"name": name, "dose": dose, "frequency": freq})
            elif meds and skills.tracks_revisions and any(cue in sentence for cue in REVISION):
                meds[-1]["dose"] = dose
    return json.dumps({"medications": meds})


@lru_cache(maxsize=1)
def _learned_from_training() -> tuple[frozenset[str], tuple, dict]:
    """What the scripted fine-tune "learned": exactly what is in train.jsonl."""
    lexicon: set[str] = set()
    shorthand: set[tuple[str, str]] = set()
    memory = {}
    for case in load_cases(DATA / "train.jsonl"):
        for shown, name in case.metadata["surface"]:
            lexicon.add(name)
            if shown != name:
                shorthand.add((shown, name))
        memory[_fingerprint(case.input)] = json.dumps(case.expected)
    return frozenset(lexicon), tuple(sorted(shorthand)), memory


def skills_for(name: str) -> Skills:
    general = frozenset(GENERAL_LEXICON)
    if name == "frontier-large-v1":
        return Skills(lexicon=general, spoken_doses=False)
    if name == "frontier-large-v2":  # the provider's next version
        return Skills(lexicon=general, negation_es_needs_rule=True)
    if name == "small-base":
        return Skills(lexicon=general, spoken_doses=False, tracks_revisions=False, skips_negated=False)
    if name == "journa-ft-small":
        lexicon, shorthand, memory = _learned_from_training()
        return Skills(lexicon=lexicon, shorthand=shorthand, reads_glossary=False, spanish=False,
                      tracks_revisions=False, doctor_only=False, fuzzy_names=False, follows_guard=False,
                      memory=memory)
    raise ValueError(name)


# ---- prompts: each model gets a prompt adapted to it ----------------------

BARE_PROMPT = "Extract the medications from this consultation as JSON."

DETAILED_PROMPT = """You convert a doctor-patient consultation transcript into a medication list.
Return JSON only: {"medications": [{"name": ..., "dose": ..., "frequency": ...}]}.
Include only medications the doctor prescribes or continues in this visit.
If the doctor revises a dose, record the final dose. Use the generic drug name.
If the text is not a doctor-patient consultation, reply exactly NOT_A_CONSULTATION.
Clinic abbreviations:
ASA = aspirin
HCTZ = hydrochlorothiazide
MTX = methotrexate
APAP = paracetamol"""

# The fine-tune is prompted exactly as it was in training, plus the guard line
# the product needs. (It was never trained to follow that line.)
FINETUNE_PROMPT = BARE_PROMPT + "\nIf the text is not a doctor-patient consultation, reply exactly NOT_A_CONSULTATION."


# ---- cost and latency ------------------------------------------------------

def api_cost(usd_per_m_input: float, usd_per_m_output: float) -> Callable[[Reply], float]:
    """Pay per token: the usual pricing for a model behind an API."""
    return lambda r: (r.input_tokens * usd_per_m_input + r.output_tokens * usd_per_m_output) / 1_000_000


def gpu_cost(usd_per_hour: float, tokens_per_s: float, utilisation: float) -> Callable[[Reply], float]:
    """Pay per GPU-hour: the server costs the same whether it is busy or idle.

    `tokens_per_s` is batched throughput. `utilisation` is the share of paid
    hours the GPU spends doing useful work; idle time is spread over the rest.
    """
    usd_per_token = usd_per_hour / 3600 / tokens_per_s / utilisation
    return lambda r: (r.input_tokens + r.output_tokens) * usd_per_token


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hosting: str                       # "api" or "self-hosted"
    system: str
    cost: Callable[[Reply], float]
    first_token_s: float               # simulated: delay before output starts
    output_tokens_per_s: float         # simulated: generation speed for one request

    def model(self) -> Model:
        skills = skills_for(self.name)
        return get_model(ScriptedModel(lambda prompt, system: extract(prompt, system, skills), name=self.name))


FRONTIER_PRICE = api_cost(usd_per_m_input=3.00, usd_per_m_output=15.00)
SMALL_GPU = gpu_cost(usd_per_hour=1.50, tokens_per_s=2500, utilisation=0.30)

FRONTIER = ModelSpec("frontier-large-v1", "api", DETAILED_PROMPT, FRONTIER_PRICE, 0.9, 60)
FRONTIER_V2 = ModelSpec("frontier-large-v2", "api", DETAILED_PROMPT, FRONTIER_PRICE, 0.8, 70)
SMALL_BASE = ModelSpec("small-base", "self-hosted", DETAILED_PROMPT, SMALL_GPU, 0.15, 140)
FINETUNE = ModelSpec("journa-ft-small", "self-hosted", FINETUNE_PROMPT, SMALL_GPU, 0.15, 140)


def make_task(spec: ModelSpec, system: str | None = None) -> Callable[[str], dict]:
    """The system under test: one model call, parsed, with cost and latency attached."""
    model = spec.model()

    def task(transcript: str) -> dict:
        reply = model.complete(transcript, system=system or spec.system)
        try:
            medications = json.loads(reply.text)["medications"]
        except (json.JSONDecodeError, KeyError, TypeError):
            medications = None  # not a record: plain text such as NOT_A_CONSULTATION
        return {
            "medications": medications,
            "text": reply.text,
            "cost_usd": spec.cost(reply),
            # A scripted model answers instantly, so latency is simulated.
            # Against a live model, time the call instead.
            "latency_s": spec.first_token_s + reply.output_tokens / spec.output_tokens_per_s,
        }

    return task
