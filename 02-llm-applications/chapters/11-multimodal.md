# Chapter 11: Multimodal inputs

## What you will learn

- What it means for a model to accept images, documents and audio, and how each is turned into tokens you pay for.
- What models read well in an image or a PDF, what they read badly, and when to parse a document yourself first.
- The two ways to handle audio: transcribe first, or give the model the audio directly.
- The speech-to-text basics you need to judge a transcript: word error rate, speaker separation, timestamps and domain vocabulary.
- Why errors compound across the stages of an audio pipeline, and where a vocabulary list and a human confirmation step stop them.
- What changes when recordings are sensitive and when the voice is live.

Every chapter so far has sent text to a model. Many real inputs are not text: a photo of a damaged parcel, a scanned contract, a recorded consultation. This chapter covers how those inputs reach a model and what goes wrong on the way.

The running example is Journa, the clinical note-taker. Chapter 4 built the step that turns a consultation transcript into a structured record. That chapter assumed the transcript was correct. Here the transcript comes from a recording, and it is not.

All code is in `code/ch11/`. Two things in it are stand-ins, and it is worth being exact about which. No speech recogniser runs in this book: `ch11/transcribe.py` ignores the audio file and returns a prepared transcript with realistic errors in it. And the extraction model is a `ScriptedModel`, as elsewhere in the book. Everything else is real code doing real work on that text: the error-rate measurement, the correction step, the evidence checks and the confirmation step. The medical content is illustrative only and is not clinical guidance.

## What multimodal means

A **multimodal** model accepts more than one kind of input in the same request: text, images, documents, audio, sometimes video. You do not call a separate "image model". You put an image next to your text in the message, and the same model reads both and answers in text.

Inside the model, everything becomes tokens (the units a model reads and that you are billed for, from chapter 1). An image is cut into patches and each patch becomes a few tokens. Audio is cut into short slices of time and each slice becomes tokens. Once converted, they sit in the context window alongside your text tokens, and the model attends to all of them together. Three consequences follow:

1. Non-text inputs cost input tokens, often many more than you would guess. A page of a PDF sent as an image can cost more than the same page as text.
2. They fill the context window (the limit on how much a model can read in one request). Twenty high-resolution images can use more of it than a long document.
3. Everything you know about prompts still applies. The model needs to be told what to look for and what shape to answer in, exactly as with text.

Image and PDF input are widely supported among the large hosted models; audio input is less uniform. Check the model's documentation before you design around a modality.

## Images

### How an image is sent

**Vision input** means giving a model an image to read. In an API request the image travels inside a user message as a content part, next to the text parts. There are three ways to supply it: the bytes themselves, encoded as base64 text inside the request; a URL the provider fetches; or a file you uploaded earlier through the provider's file API, referenced by an identifier. Inline bytes are simplest for small images. Uploading first is better when the file is large or when you will ask several questions about it.

### What an image costs

**Image tokens** are the input tokens an image is converted into. The count depends on the image's size in pixels and on the provider's rules, not on what the picture shows. A blank white page costs the same as a dense invoice of the same dimensions.

As one concrete example, Google's documentation for the Gemini API (checked 1 December 2026) says an image of 384 by 384 pixels or smaller costs 258 tokens, and a larger image is cut into tiles of 768 by 768 pixels at 258 tokens per tile. Its worked example is a 960 by 540 image, which becomes six tiles: 1,548 tokens. The same documentation describes a `media_resolution` setting on newer models that caps the tokens spent per image, trading detail for cost. Other providers use different formulas, and all of them change, so treat the numbers as an example of the shape: cost grows with resolution, in steps.

That gives you a dial. Downscaling a 12-megapixel phone photo before sending is cheaper and faster, but resolution is also what lets a model read small text, so the right setting depends on the task. To find a serial number on a product label, keep the resolution and crop to the label. To decide whether a photo shows a cracked screen, a small image is enough.

### What models read well and badly

Models are good at describing a scene, reading clear printed text, answering questions about a simple chart, and finding the gist of a screenshot. They are less reliable in a few known areas, and these are the ones that reach production:

- **Dense tables.** With many rows and columns, a model can shift a value into the neighbouring column or skip a row. The output looks tidy, so the mistake is hard to see.
- **Small or low-contrast text.** If the text is a few pixels tall after the provider's resizing, the model fills the gap with something plausible. A long number is the worst case: one wrong digit still looks like a number.
- **Handwriting.** Neat handwriting often works; a doctor's note or a hurried form often does not, and the model rarely says it could not read it.
- **Counting and exact positions.** "How many items are on the shelf" and "which box is ticked" are weaker than you would expect.
- **Rotated, skewed or cropped pages.** Photos of documents taken at an angle lose accuracy.

The common thread is the one from chapter 10: the model produces a fluent answer whether or not it could read the source, and with an image there is no text to check a quote against. The checks have to come from elsewhere: ask for the value and the surrounding words, validate formats in code (an order number matches `A-` and four digits, a total equals the sum of its lines), and send low-confidence fields to a person.

**OCR**, optical character recognition, is the older, dedicated technology for turning an image of text into text. An OCR engine reports each word with its position on the page and a confidence score, and it does not invent text that is absent, though it does misread characters. A multimodal model understands layout and meaning far better but gives you no positions or confidence by default. The two are often combined: OCR for the characters, a model for the meaning.

## Documents

A PDF is a container. It may hold real text (a contract exported from a word processor), only pictures of pages (a scan), or a mixture. There are three ways to give one to a model.

**As text.** You extract the text with a PDF library and send that. It is the cheapest option and the result can be searched, quoted and verified in code. It loses everything visual: tables turn into runs of numbers, columns interleave, charts and signatures vanish. A scanned PDF yields no text at all.

**As page images.** Each page is rendered to an image and the model reads it as vision input. This keeps layout, tables, charts and stamps, and works on scans. It costs image tokens per page and inherits every weakness listed above.

**As both.** Several providers now accept a PDF directly and do both for you. Google's documentation (checked 1 December 2026) says its models take PDFs of up to 1,000 pages, extract the embedded text alongside the page images, and charge about 560 tokens per page at the default resolution on current models. A 90-page contract would be roughly 50,000 input tokens before you ask anything. Chapter 6 showed the equivalent document input in the Anthropic API.

Giving the model the whole file is the right first version. Parse the document yourself first when one of these is true:

- **You need to verify quotes or cite passages.** Chapter 10's citation check needs the source as text. Extract it and keep it.
- **The document is long and you only need part of it.** Extract the text, select the relevant sections (chapter 6), and send those.
- **The content is mostly tables.** A table parser, or the original spreadsheet, gives exact cells. A model reading a picture of a table gives approximately the right cells.
- **Volume is high.** At thousands of documents a day, text extraction plus a small model costs a fraction of page images into a large one.
- **You need positions**, for example to highlight the source of an extracted field on the page. OCR gives coordinates; a model does not.

## Audio

There are two ways to get the content of a recording into a model.

**Transcribe first.** **Speech-to-text** is software that converts recorded speech into written words; the conversion is called **transcription** and its output is a transcript. A dedicated speech-to-text service returns the words with timestamps, and usually speaker labels and per-word confidence scores. You then send the transcript to a language model as ordinary text.

**Native audio input.** Some multimodal models accept the audio itself. You attach the recording to the request the way you attach an image, and the model both hears it and reasons about it in one call. Audio is priced in tokens by duration: Google's documentation (checked 1 December 2026) gives 32 tokens per second, so Journa's 12-minute recording is 720 seconds, or 23,040 input tokens.

Native audio keeps what a transcript throws away, such as tone and hesitation, and it is one call instead of two. For a quick summary of a meeting it may be all you need.

For anything that must be checked, transcribe first, even if the transcriber is itself a multimodal model. The transcript is an intermediate artefact you can store, read, search, measure and correct. A clinician can be shown the sentence a medication came from. A test can compare today's transcript with last month's. If the model goes straight from sound to a structured record, there is nothing in the middle to inspect when the record is wrong, and you cannot tell whether it misheard or misread. That inspectable middle is the reason most audio products are pipelines.

### Judging a transcript

Four properties of a transcript decide whether the stages after it can work.

**Word error rate (WER)** is the standard accuracy measure for speech-to-text. Take a reference transcript that a person has checked, and count the minimum number of word edits needed to turn the reference into the machine's transcript. There are three kinds of edit: a substitution (a wrong word), a deletion (a word missing) and an insertion (an extra word). WER is the total divided by the number of words in the reference. It is the edit distance you may know from string algorithms, computed over words.

**Speaker diarisation** is working out who spoke when, and labelling each segment of the transcript with a speaker. Recognition and diarisation are separate problems and fail separately: a transcript can have every word right and give a sentence to the wrong person. Diarisation is weakest on short turns ("yes", "and two if it's bad") and where people talk over each other.

**Timestamps** tie each word or segment to a moment in the recording. They are what lets a reviewer click on a field in the record and hear the five seconds it came from. Keep them through every later stage.

**Domain vocabulary** is the set of words your field uses that ordinary speech does not: drug names, product codes, surnames, legal terms. A recogniser prefers words it has seen often, so a rare word tends to come out as common words that sound similar. Most speech-to-text services let you supply a list of expected terms to bias recognition towards them, and when the transcriber is a language model you can put the list in the prompt. You can also repair the transcript afterwards against the same list, which is what the code below does.

## Case: Journa's audio pipeline

Journa records consultations, with consent, and produces a draft record for the clinician. The pipeline has the shape nearly every audio feature has:

1. **Capture**: record the audio, with the best microphone placement you can arrange.
2. **Transcribe**: speech-to-text, with speakers and timestamps.
3. **Correct**: repair known kinds of transcript error.
4. **Extract**: a model turns the transcript into a structured record (chapter 4).
5. **Confirm**: a person approves the risky fields before the record is final.

The first version had only stages 1, 2 and 4. In a pilot, a clinician found a draft record listing hydroxychloroquine 25 mg for a patient with an itchy rash. She had prescribed hydroxyzine. Two different medicines, and nothing in the pipeline had raised a concern.

The recording is 12 minutes long. The repository holds a condensed version of the consultation, about 500 words, so that you can read all of it: `data/reference.txt` is the transcript a person checked against the audio, and `data/asr_output.txt` is what the stand-in transcriber returns. Each line is a segment with a start time and a speaker:

```text
[04:30] DOCTOR: For the itching I'm going to prescribe hydroxyzine, twenty-five milligrams.
[04:37] DOCTOR: One tablet at night.
[04:39] PATIENT: And a second one if the itching is really bad.
[04:43] DOCTOR: Let's see how you get on with one first. It can make you drowsy, so don't drive after taking it.
```

And the same moment as the recogniser heard it:

```text
[04:30] DOCTOR: For the itching I'm gonna prescribe hydroxy zeen, twenty-five milligrams.
[04:37] DOCTOR: One tablet at night. And a second one if the itching is really bad.
[04:43] DOCTOR: Let's see how you get on with one first. It can make you drowsy, so don't drive after taking it.
```

Two things went wrong in three lines. The drug name was split into two sounds-alike fragments. And the patient's short question was attached to the doctor's turn, so it now reads as the doctor's instruction.

### Measuring the transcript

`ch11/wer.py` computes word error rate for real. Both transcripts are normalised first (lower case, punctuation removed, hyphens split) so that "Twenty-five," and "twenty five" count as the same words. Then a standard edit-distance table is filled in over words, and the path back through the table says which reference word met which transcript word:

```python
def align(reference: list[str], hypothesis: list[str]) -> Alignment:
    """Edit distance over words, keeping the path so we know which word met which."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            same = reference[i - 1] == hypothesis[j - 1]
            cost[i][j] = min(
                cost[i - 1][j - 1] + (0 if same else 1),  # match or substitution
                cost[i - 1][j] + 1,  # deletion: a reference word is missing
                cost[i][j - 1] + 1,  # insertion: an extra word appeared
            )
    ...
```

Keeping the alignment pays for itself, because two more measurements fall out of it. One looks only at the medicine names in `data/vocabulary.txt`: each time one was really said, did the transcript get it? The other compares speaker labels on every aligned word.

```text
$ python -m ch11.wer
stand-in transcriber against the human-checked reference
  reference words: 495
  substitutions 10, deletions 3, insertions 4
  word error rate: 17/495 = 3.4%
  medicine names: 10 said, 2 lost ['metformin -> forming', 'hydroxyzine -> zeen']
  words given to the wrong speaker: 11/492 = 2.2%
```

A word error rate of 3.4% is a good transcript by any general standard. (The figure describes the prepared transcript, not a real recogniser.) But the errors are not spread evenly. Most are harmless: "going to" became "gonna", "fortnight" became "fort night", an "um" was dropped. Two of them are medicine names, which is 2 of the 10 times a medicine was named. And the speaker error does not appear in the WER at all, because every word in that sentence is correct.

This is the main thing to know about WER: it weights every word equally and your application does not. Report it, and next to it report an error rate on the words that matter to you, and a speaker error rate if speakers matter.

### What the errors do downstream

Stage 4 is chapter 4's extraction: a prompt asks for every medicine with its dose, frequency and status, with the supporting transcript lines copied as evidence quotes (the word-for-word source of each field), validated by a Pydantic model. Run it on the raw transcript:

```text
$ python -m ch11.extract
record extracted from the raw transcript
  allergies: penicillin
  continue metformin           500 mg      twice a day
  changed  lisinopril          20 mg       once a day
  stop     naproxen            not stated  not stated
  new      hydroxychloroquine  25 mg       one tablet at night, a second if the itching is bad
  new      paracetamol         not stated  when needed
compared with the record the clinician signed off:
  name: 'hydroxychloroquine', should be 'hydroxyzine'
  hydroxyzine frequency: 'one tablet at night, a second if the itching is bad', should be 'one tablet at night'
```

The model here is scripted, and `ch11/extract.py` says how: it does what a capable model plausibly does with a noisy transcript. Three behaviours are worth separating.

It read "met forming, five hundred milligrams twice a day" and wrote metformin. That is correct, and it is a silent repair: the record contains a word the transcript does not.

It read "hydroxy zeen" and repaired that too, to a medicine name it knows well, and chose the wrong one. This is the same behaviour as the helpful repair. A live model would often get this one right, because "for the itching" is a strong hint, and would sometimes not. The output looks identical in both cases.

It believed the speaker labels. The sentence about a second tablet is labelled DOCTOR, so it became part of the dosing instruction.

This is what **compounding errors** means in a pipeline: each stage treats the previous stage's output as true, so an early mistake is not just carried along, it is built upon. The transcription error produced a garbled word. The extraction step converted the garbled word into a clean, confident, wrong one. By the time a person sees it, the evidence that anything was uncertain is gone. The arithmetic is also unkind. If a medicine name survives transcription 95% of the time, speaker labelling 97% and extraction 96%, then an entry is fully right about 88% of the time, and a record with five medicines has all five right barely half the time (exercise 4 works this through).

### Fix 1: a vocabulary list

The correction stage repairs near-misses against the clinic's medicine list before the model sees the transcript. `ch11/correct.py` slides over each segment, joins runs of one to three words (a recogniser tends to split an unknown word into pieces), and compares the joined letters with every vocabulary term using the standard library's `difflib`:

```python
def _match_at(tokens: list[str], i: int, vocabulary: list[str], threshold: float) -> tuple[int, str, float] | None:
    """Is a run of 1, 2 or 3 words starting at `i` nearly a vocabulary term? Best run wins."""
    best: tuple[int, str, float] | None = None
    for n in (1, 2, 3):  # a recogniser often splits an unknown word into several
        window = tokens[i : i + n]
        if len(window) < n or any(_letters([w]) in vocabulary for w in window):
            break  # ran off the end, or reached a term that is already right
        joined = _letters(window)
        if len(joined) < MIN_LETTERS:
            continue
        term, similarity = max(
            ((t, SequenceMatcher(None, joined, t).ratio()) for t in vocabulary), key=lambda pair: pair[1]
        )
        if similarity >= threshold and (best is None or similarity > best[2]):
            best = (n, term, similarity)
    return best
```

Every replacement is logged with its timestamp, what was heard and the similarity score. The log matters as much as the fix, because a correction is itself a guess and a reviewer should be able to see it.

```text
$ python -m ch11.correct
[00:50] 'met forming' -> 'metformin' (similarity 0.95)
[04:30] 'hydroxy zeen' -> 'hydroxyzine' (similarity 0.82)

before correction
  ...
  word error rate: 17/495 = 3.4%
  medicine names: 10 said, 2 lost ['metformin -> forming', 'hydroxyzine -> zeen']
after correction
  ...
  word error rate: 13/495 = 2.6%
  medicine names: 10 said, 0 lost []
  words given to the wrong speaker: 11/491 = 2.2%
```

WER moved a little, from 3.4% to 2.6%. The number that matters moved from 2 lost names to 0. The model now reads "hydroxyzine" and has nothing to guess.

Be clear about the limits of this step. It is string matching, and the threshold is a trade-off: at 0.8 it makes these two fixes and nothing else, and at 0.6 it also rewrites "morning" as "metformin" (exercise 1). It can only map a near-miss onto a listed term. It cannot help when the recogniser returns a different real medicine that sounds similar, because that word is already a perfect match for something in the list (exercise 2). And it does nothing for the speaker mix-up. Biasing the recogniser with the list at transcription time is the other half; the stand-in here cannot show it.

A model can do the correction stage too, with better use of context and the same risk of a fluent wrong repair. If you use one, have it return a list of changes, and apply and log them in code.

### Fix 2: a confirmation step

With the vocabulary fix in place one error remains, and no amount of text processing will find it: the words are right, and they are attributed to the wrong person. The cheapest reliable check is the person who was in the room. So the last stage puts each medicine in front of the clinician with its evidence, and the record cannot be finalised until each one has a decision.

`ch11/confirm.py` builds the review screen. Two design points are in the code. First, the model is asked only for quotes; code finds each quote in the transcript and takes the timestamp and speaker from the segment it came from, so those cannot be invented. Second, code attaches flags that direct attention: the evidence was not found in the transcript, the transcript was corrected at that point, or the medicine's name does not appear in its own evidence. That last flag is what would have caught the original incident:

```text
$ python -m ch11.confirm
flags when the raw transcript goes straight to extraction:
  metformin: the name 'metformin' does not appear in the evidence
  hydroxychloroquine: the name 'hydroxychloroquine' does not appear in the evidence

review screen after vocabulary correction:
CONTINUE metformin, 500 mg, twice a day
    [00:50] DOCTOR: Good. Let's go through your medicines first. Are you still taking the metformin, five hundred milligrams twice a day?
    CHECK: transcript corrected here: heard 'met forming', replaced with 'metformin'
CHANGED  lisinopril, 20 mg, once a day
    [04:53] DOCTOR: Now the blood pressure. I'd like to increase the lisinopril from ten to twenty milligrams once a day.
STOP     naproxen, not stated, not stated
    [05:05] DOCTOR: Same time. And I'd like you to stop the naproxen for now.
NEW      hydroxyzine, 25 mg, one tablet at night, a second if the itching is bad
    [04:30] DOCTOR: For the itching I'm gonna prescribe hydroxyzine, twenty-five milligrams.
    [04:37] DOCTOR: One tablet at night. And a second one if the itching is really bad.
    CHECK: transcript corrected here: heard 'hydroxy zeen', replaced with 'hydroxyzine'
NEW      paracetamol, not stated, when needed
    [05:13] DOCTOR: Paracetamol when you need it, and we can talk about physio therapy next time.

finalise with one decision: refused (lisinopril has not been reviewed)
finalise with the clinician's five decisions:
  allergies: penicillin
  continue metformin           500 mg      twice a day
  changed  lisinopril          20 mg       once a day
  stop     naproxen            not stated  not stated
  new      hydroxyzine         25 mg       one tablet at night
  new      paracetamol         not stated  when needed
```

Both silent repairs are flagged in the first block, the right one and the wrong one. Code cannot tell them apart and does not need to: the model wrote something the transcript does not contain, and that is enough to ask a person.

No flag fires on the second-tablet instruction. The clinician catches it by reading the line at 04:37, with the timestamp there to replay the audio if she is unsure. In the script her decisions come from `data/clinician_review.json`, which stands in for clicks on a screen; she edits the frequency and confirms the rest. `finalise` refuses to produce a record while any medicine lacks a decision. There is no "confirm all" default, because a default is what people use when they are busy.

Flags order the reviewer's attention; they do not decide what gets reviewed. For a field where an error can hurt someone, review is mandatory whether or not a flag fired. For low-risk fields you can review only what is flagged.

### The three versions together

```text
$ python -m ch11.pipeline
pipeline                     WER  names lost  record errors
transcribe, extract         3.4%           2              2
+ vocabulary correction     2.6%           0              1
+ clinician confirmation    2.6%           0              0
```

One consultation is an illustration, not an evaluation. What carries over is the pattern: a transcript metric that looked fine, a record wrong in two fields, one fix at the stage where the error began, and a person at the end for what no stage can see. A proper measurement needs a set of recordings with checked transcripts and records, scored per stage as well as end to end. Book 5 covers building that.

## Privacy of recordings

A recording is more sensitive than the text made from it. It carries a voice, which identifies a person, and it captures everything said in the room, including what has nothing to do with your feature: a remark about a relative, a phone call in the background. Design for that from the start.

- **Consent and notice.** People must know they are being recorded and what it is used for. In many places this is a legal requirement, and for health data the rules are stricter. Involve whoever owns compliance before you record anything.
- **Where the audio goes.** Sending audio to a provider's API is sending personal data to a third party. Read the provider's data terms: whether inputs are retained, for how long, whether they are used for training, and in which region they are processed. Health and legal customers often require specific contractual terms before any data leaves.
- **Retention.** Decide how long you keep the audio. Keeping it lets a reviewer replay a moment and lets you re-run improved pipelines; deleting it once the record is confirmed reduces what a breach can expose. Many teams keep audio for a short fixed window and the transcript for longer.
- **Access and logs.** Transcripts end up in logs, traces and error reports unless you prevent it. Apply the same access controls to those as to the record itself, and keep raw transcripts out of general-purpose logging.
- **Test data.** Do not copy real recordings into a development environment. Use recordings made for the purpose, with consent, or acted scripts.

## Live voice, briefly

Everything above processes a finished recording. A live feature, such as captions during the consultation or a voice assistant, adds a time budget. In conversation a pause of a second feels long, and the pipeline of speech-to-text, a model, and text-to-speech has to fit inside it.

Two techniques carry most of the load. **Streaming transcription** returns words while the person is still speaking, as partial results that are revised as more audio arrives, so the next stage can start early. **Turn-taking** is deciding when the speaker has finished: wait too little and you interrupt them, wait too long and the system feels slow. Systems detect the end of a turn from silence and, increasingly, from the meaning of what was said, and they must also handle the user interrupting the system's own speech.

Some providers offer speech-to-speech models that take audio in and return audio out, removing two hops at the cost of the inspectable transcript in the middle. A voice agent is not built here. Live voice trades accuracy for speed at every stage, so correction and confirmation matter more there.

## Testing with realistic, messy inputs

Multimodal features fail on the inputs you did not try. Build the test set from the conditions you will meet:

- **Audio**: background noise, a speaker far from the microphone, two people talking at once, accents, fast speech, short turns, numbers that sound alike ("fifteen" and "fifty"), and the vocabulary of your field.
- **Images**: phone photos at an angle, poor light, glare, a thumb over the corner, low resolution, a page photographed upside down.
- **Documents**: scans, two-column layouts, tables that run across pages, handwriting in the margins, forms with stamps over the text.

Keep a checked reference for each and score every stage. Include inputs where the right behaviour is to say "I cannot read this". Add every production failure to the set.

## Tool walkthrough: the Google Gen AI SDK

The stand-in transcriber is the one part of the pipeline with no real implementation. Here is how it would be written with Gemini through Google's `google-genai` Python package. This code was written from the documentation at `https://aistudio.google.com/docs/audio`, `https://aistudio.google.com/docs/image-understanding`, `https://aistudio.google.com/docs/document-processing` and `https://aistudio.google.com/docs/interactions` (the pages that `ai.google.dev/gemini-api/docs/...` now redirects to), checked on 1 December 2026. It was not executed for this book, because it needs an account and a key. The documentation presents the Interactions API (`client.interactions.create`) as the current interface and the older `generateContent` call as legacy, and says the Interactions API needs `google-genai` 2.3.0 or later. Model names change; `gemini-4-hydrogen` is the one the documentation's samples used on that date.

Transcription with speakers and timestamps. The file is uploaded first, then referenced; the documentation says inline audio is limited to a total request size of 20 MB.

```python
from google import genai

client = genai.Client()  # reads the API key from the environment

VOCABULARY = "amlodipine, hydroxyzine, lisinopril, metformin, naproxen"  # from vocabulary.txt

segment_schema = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "timestamp": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["speaker", "timestamp", "content"],
            },
        }
    },
    "required": ["segments"],
}

uploaded = client.files.upload(file="consult.mp3")

interaction = client.interactions.create(
    model="gemini-4-hydrogen",
    input=[
        {"type": "text", "text": (
            "Transcribe this consultation word for word. Label each segment DOCTOR or PATIENT "
            "and give its start time as MM:SS. Medicine names that may occur: " + VOCABULARY
        )},
        {"type": "audio", "uri": uploaded.uri, "mime_type": uploaded.mime_type},
    ],
    response_format={"type": "text", "mime_type": "application/json", "schema": segment_schema},
)
print(interaction.output_text)  # JSON text; parse it into Segment objects
```

That replaces the body of `transcribe()` in `ch11/transcribe.py`: parse `output_text` and build the same list of `Segment` objects. Nothing downstream changes. The vocabulary list in the prompt is the recognition-time hint described earlier. To know the cost before sending, the documentation shows `client.models.count_tokens(model="gemini-4-hydrogen", contents=[uploaded])`. At the documented 32 tokens per second, the 12-minute recording is 23,040 input tokens; at the $1.50 per million input tokens listed for that model on Google's pricing page on 1 December 2026, that is about $0.035 for the audio, before output tokens. The same page lists some models with a separate, higher audio rate, so check the line for the model you choose.

An image goes in the same way, as another content part. Small files can be sent inline as base64:

```python
import base64

with open("medication_box.jpg", "rb") as f:
    image_bytes = f.read()

interaction = client.interactions.create(
    model="gemini-4-hydrogen",
    input=[
        {"type": "image", "data": base64.b64encode(image_bytes).decode("utf-8"), "mime_type": "image/jpeg"},
        {"type": "text", "text": "Read the medicine name and strength printed on this box. "
                                 "If any part is unreadable, say which part."},
    ],
)
print(interaction.output_text)
```

What the tool adds over the plain-Python version is the two stages this book could not run: hearing and seeing. What it does not add is any of the rest. A language model used as a transcriber can also "repair" what it hears, so the measurements, the correction log and the confirmation step apply unchanged.

This is one option. The alternative for the first stage is a dedicated speech-to-text API, from the same cloud providers or from specialists such as Deepgram and AssemblyAI; Google's pricing page also lists transcription-specific Gemini models billed per minute. Dedicated services typically return per-word timestamps and confidence scores and accept vocabulary lists as a first-class feature. Compare candidates the way this chapter did: on your own recordings, with WER, a key-term error rate and a speaker error rate.

## Common mistakes

- **Judging a transcript by WER alone.** A 3% error rate can hide the two words that matter. Track an error rate on your domain terms and on speaker labels as well.
- **Scoring WER without normalising.** "25 mg" against "twenty-five milligrams" counts as errors on words that were heard correctly (exercise 3). Normalise both sides the same way, and compare vendors with one normaliser.
- **Letting the model tidy the transcript silently.** A repaired word looks the same whether the repair was right or wrong. Compare what the model wrote with what the transcript says, and flag differences.
- **Throwing away timestamps and speakers.** Without them a reviewer cannot get from a field in the record to the moment in the recording.
- **Sending full-resolution images by default,** or shrinking them until the text is unreadable. Choose the resolution for the task and measure both cost and accuracy.
- **Trusting numbers read from an image of a table.** Validate totals and formats in code, or parse the table from the source file.
- **Going from audio straight to structured output** for anything that must be audited. Keep the transcript as a stored, checkable intermediate.
- **A "confirm all" button.** If review is the safety mechanism, make each high-risk item a separate decision.
- **Testing with clean studio recordings and scanned-flat pages.** Production input is noisier than your demo.
- **Treating recordings like any other payload.** Decide consent, retention, provider data terms and log hygiene before the first real recording is made.

## Summary

Multimodal models take images, documents and audio in the same request as text and convert all of it into tokens, so non-text input has a token cost and a share of the context window. Images are priced by size; resolution buys the ability to read small text. Models read scenes and clear print well and are unreliable on dense tables, small text, handwriting and counting, without signalling that they are unsure. PDFs can go in as text, as page images or as both; parse them yourself when you need verifiable quotes, exact tables, positions or low cost at volume.

For audio, transcribing first gives you an intermediate you can measure and correct, which is why audio features are pipelines: capture, transcribe, correct, extract, confirm. Word error rate measures the transcript overall and says little about the few words your application depends on, or about who said them. Errors compound: each stage believes the last, and a model turns a garbled word into a confident wrong one. Journa's fixes were a vocabulary list at the stage where the error started and a mandatory human confirmation of each medicine, with code-generated flags and timestamps to make that review quick. Recordings are sensitive data, live voice adds a latency budget, and tests have to use inputs as messy as production.

## Terms introduced

- **multimodal**: describes a model that accepts more than one kind of input, such as text, images, documents and audio, in the same request.
- **vision input**: an image given to a model as part of a message for it to read.
- **image tokens**: the input tokens an image is converted into, determined by its pixel dimensions and the provider's rules.
- **OCR**: optical character recognition, dedicated software that converts an image of text into text, usually with positions and confidence scores.
- **speech-to-text**: software that converts recorded speech into written words.
- **transcription**: the act of converting speech to text; its output is a transcript.
- **word error rate**: substitutions plus deletions plus insertions needed to turn a reference transcript into the machine's transcript, divided by the number of words in the reference.
- **speaker diarisation**: working out who spoke when in a recording and labelling each segment of the transcript with a speaker.
- **native audio input**: giving a multimodal model the audio itself, instead of a transcript, so that one call both hears and reasons.

## Interview questions

**1. A PDF needs to go into a model. What are your options and how do you choose?**
Extract the text and send that, render the pages as images, or use a provider feature that does both. Text is cheapest and lets code verify quotes, but loses layout and fails on scans. Page images keep tables, charts and stamps but cost image tokens per page and are unreliable on dense tables and small print. I start by giving the model the whole file, and parse first when I need citations checked in code, exact table values, positions on the page, or low cost at high volume.

**2. What is word error rate, and why is it not enough to judge a transcript?**
It is the number of word substitutions, deletions and insertions between a checked reference and the machine transcript, divided by the reference length. It treats every word as equally important and ignores who spoke. A transcript can score 3% and have a drug name wrong, or score perfectly on a sentence that is attributed to the wrong speaker. I report WER together with an error rate on domain terms and a speaker error rate, after normalising both transcripts the same way.

**3. When would you give the model audio directly, and when would you transcribe first?**
Direct audio is one call and keeps tone and hesitation, so it suits summaries and tasks where nobody needs to audit the result. I transcribe first when the output must be checked: the transcript can be stored, measured against a reference, corrected, and shown to a reviewer with timestamps. Without it, when the final output is wrong I cannot tell whether the model misheard or misread.

**4. In a transcribe-then-extract pipeline a drug name ends up wrong in the record. How do you debug and fix it?**
I look at each stage's output for that recording. If the transcript has the name garbled, the error began in transcription and the extraction model "repaired" it to something plausible. The fix at the source is domain vocabulary: bias the recogniser with a term list and repair near-misses against the list afterwards, logging each change. Then I add a check that the name in the record appears in its evidence quote, and a mandatory human confirmation for medications, because a sound-alike that is itself a real drug passes every automatic check.

**5. How do image inputs affect cost and latency, and what can you control?**
Images are converted into tokens based on pixel size, typically in tiles, so a large photo can cost thousands of input tokens and several images can dominate a request. I control it by cropping to the region that matters, downscaling when fine detail is not needed, and using the provider's resolution setting where there is one. I measure accuracy at each setting on real inputs, because too low a resolution makes small text unreadable and the model will guess.

**6. What does "errors compound" mean in a multi-stage pipeline, and how do you design against it?**
Each stage treats its input as true, so mistakes multiply instead of averaging out: three stages at 95 to 97% each leave about 88% of items fully correct. Worse, a later stage can launder an early error into a confident, clean-looking output. I design against it by keeping intermediates inspectable, carrying uncertainty forward (confidence scores, correction logs, timestamps), checking each stage's output against the previous one in code, measuring every stage separately, and putting a person at the point where the remaining risk is unacceptable.

**7. What privacy issues are specific to audio?**
A voice identifies a person, and a recording captures everything said, including things unrelated to the task. I need consent and notice, clarity on where the audio is processed and under what provider terms, a retention period for audio that is usually shorter than for the transcript, access controls on transcripts in logs and traces, and test data that is not real customer audio.

**8. What makes live voice harder than processing a recording?**
There is a latency budget of a fraction of a second across recognition, the model and speech output. That forces streaming transcription with partial results that get revised, and a turn-taking decision about when the speaker has finished, including handling interruptions. Accuracy is lower than offline because the system commits before it has all the audio, so confirmation of important details matters more.

## Exercises

Solutions are in `code/ch11/solutions/`. Run them from the `code/` folder, for example `python -m ch11.solutions.ex1_threshold_sweep`.

1. **Threshold sweep.** Run the vocabulary corrector at similarity thresholds from 0.55 to 0.96. For each, count the changes a human would agree with and the changes that damage correct text. Explain why the lowest thresholds are worse than no correction. Solution: `ex1_threshold_sweep.py`.
2. **A sound-alike that is a real medicine.** Change the transcriber's output so that it hears "hydralazine" instead of "hydroxy zeen", and add hydralazine to the vocabulary. Show that the corrector and the chapter's flags all stay silent, then add a flag based on a list of easily confused names. Solution: `ex2_sound_alike.py`.
3. **Normalisation.** Rewrite the recogniser's output so that doses appear as digits and units ("500 mg"), as many recognisers format them. Compute WER with the chapter's normaliser, then extend the normaliser to map digits and units back to words and compute it again. Solution: `ex3_normalisation.py`.
4. **Compounding.** Given per-stage accuracies of 95%, 97% and 96% for a medication entry, compute the chance one entry is fully right, the chance that all five entries in a record are right, and how both change if the vocabulary list lifts the first stage to 99%. Solution: `ex4_compounding.py`.
