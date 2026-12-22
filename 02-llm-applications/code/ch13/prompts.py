"""Every prompt the feature uses, as plain strings with {placeholders}.

All three versions of the feature import from here. Python's str.format,
LangChain's ChatPromptTemplate and LlamaIndex's PromptTemplate all accept
this placeholder syntax, so the prompts do not belong to any of them.
"""

EXTRACT_SYSTEM = (
    "You write structured clinical records from consultation transcripts. "
    "Record only what was said. Never guess a dose or a frequency."
)

EXTRACT_PROMPT = """<transcript>
{transcript}
</transcript>

Extract the symptoms, every medication mentioned (with dose, frequency and whether the
patient should continue, start or stop it) and the plan.

Reply with one JSON object and nothing else. It must match this JSON Schema:
{schema}"""

REPAIR_PROMPT = """Your reply did not pass validation:
{error}

Reply again with the complete corrected JSON object and nothing else."""

ANSWER_SYSTEM = "You answer questions about one consultation, for the clinician who ran it."

ANSWER_PROMPT = """<transcript>
{transcript}
</transcript>

Answer the question using only the transcript. Two sentences at most.
If the transcript does not contain the answer, say so.

Question: {question}"""
