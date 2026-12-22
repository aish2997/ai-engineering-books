# Glossary

Every term the book defines, with the chapter that introduces it. Where two chapters define the same term, the first is listed.

## A

- **A/B test**: an experiment that runs two versions at the same time on randomly divided users and compares their outcomes. ([Chapter 13](chapters/13-online-evaluation.md))
- **adjudication**: a designated person deciding the final label for items on which reviewers disagreed. ([Chapter 7](chapters/07-human-review.md))
- **adversarial input**: an input written on purpose to make the system misbehave, such as an attempt to override its instructions. ([Chapter 4](chapters/04-datasets.md))
- **agent**: a system in which a model runs in a loop, choosing actions and seeing their results, until it decides the task is finished. ([Chapter 10](chapters/10-agent-evals.md))
- **annotation**: the label, and any note, that a reviewer records for one item. ([Chapter 7](chapters/07-human-review.md))
- **annotator**: a person who labels outputs; also called a reviewer or labeller. ([Chapter 7](chapters/07-human-review.md))
- **answer relevance**: whether an answer addresses the question that was asked, regardless of correctness. ([Chapter 9](chapters/09-rag-evals.md))
- **axial coding (grouping)**: sorting open-coded notes into a small set of named categories. ([Chapter 8](chapters/08-error-analysis.md))
## B

- **base model**: a general-purpose trained model before any task-specific further training. ([Chapter 14](chapters/14-models.md))
- **baseline**: the run that a new run is compared against, usually the version currently in production. ([Chapter 2](chapters/02-vocabulary.md))
- **benchmark**: a public dataset with a fixed scoring method that many models are run against so their scores can be compared. ([Chapter 14](chapters/14-models.md))
- **binary judgement**: a verdict with two possible values, pass or fail. ([Chapter 6](chapters/06-llm-as-judge.md))
- **BLEU**: a metric counting how many of a candidate text's word sequences appear in a reference, with a penalty for short output; used mainly for translation. ([Chapter 11](chapters/11-task-types.md))
- **bootstrap**: estimating the uncertainty of any metric by recomputing it on many resamples of your own results drawn with replacement. ([Chapter 15](chapters/15-statistics.md))
## C

- **calibration**: checking a judge's verdicts against human labels and adjusting its prompt until its error rates are known and acceptable. ([Chapter 6](chapters/06-llm-as-judge.md))
- **canary release**: exposing a new version to a small share of users for a short time to catch breakage before a wider rollout. ([Chapter 13](chapters/13-online-evaluation.md))
- **chunk**: a passage of a document, split out so that it can be indexed, retrieved and cited on its own. ([Chapter 9](chapters/09-rag-evals.md))
- **CI (continuous integration)**: automation that runs checks on every proposed change before it is merged. ([Chapter 12](chapters/12-regression-ci.md))
- **citation accuracy**: the fraction of cited sentences whose cited passage actually supports them. ([Chapter 9](chapters/09-rag-evals.md))
- **class imbalance**: classes of very different sizes in a dataset, so that overall accuracy is dominated by the largest class. ([Chapter 11](chapters/11-task-types.md))
- **classification**: assigning each input one label from a fixed list; routing is classification whose label decides what happens next. ([Chapter 11](chapters/11-task-types.md))
- **code-based scorer**: a scorer that is ordinary deterministic code, giving the same score for the same output every time at no cost per call. ([Chapter 5](chapters/05-code-scorers.md))
- **Cohen's kappa**: agreement between two reviewers corrected for the agreement expected by chance, where 1 is perfect and 0 is chance level. ([Chapter 7](chapters/07-human-review.md))
- **confidence interval**: a range around an estimate produced by a method that captures the true value a stated share of the time, usually 95%. ([Chapter 15](chapters/15-statistics.md))
- **confusion matrix**: a table counting every (actual label, predicted label) pair, with correct predictions on the diagonal and each kind of error in its own cell. ([Chapter 11](chapters/11-task-types.md))
- **contains check**: a scorer that passes when a required piece of text appears somewhere in the output. ([Chapter 3](chapters/03-first-eval.md))
- **contamination**: when a benchmark's or test set's items were in a model's training data, so the score reflects memory as well as ability. ([Chapter 14](chapters/14-models.md))
- **context**: the retrieved chunks placed in the prompt for the model to answer from. ([Chapter 9](chapters/09-rag-evals.md))
- **control and treatment**: the group that gets the current system and the group that gets the change. ([Chapter 13](chapters/13-online-evaluation.md))
- **cost per task**: the money spent on model calls for one run; divided by the success rate it gives cost per completed task. ([Chapter 10](chapters/10-agent-evals.md))
- **coverage**: how much of the range of real inputs a dataset represents, measured against known dimensions such as topic and input type. ([Chapter 4](chapters/04-datasets.md))
- **coverage versus conciseness**: the tension between including every important point and staying short, which is why the two are measured separately. ([Chapter 11](chapters/11-task-types.md))
## D

- **data leakage**: information from the held-out set reaching the system or the person tuning it, which makes the held-out score too optimistic. ([Chapter 4](chapters/04-datasets.md))
- **dataset (eval set)**: the fixed collection of test cases an eval is run on. ([Chapter 2](chapters/02-vocabulary.md))
- **dataset versioning**: giving every change to a dataset an identifiable version and recording which version each run used. ([Chapter 4](chapters/04-datasets.md))
- **dev set**: the part of the dataset you run constantly and tune the system against. ([Chapter 4](chapters/04-datasets.md))
- **domain expert**: a person with professional knowledge of the subject the system works in, such as a practising lawyer or physician. ([Chapter 7](chapters/07-human-review.md))
- **drift**: a change over time in a system's inputs or behaviour that happens without a release. ([Chapter 13](chapters/13-online-evaluation.md))
## E

- **edge case**: an input at or beyond the boundary of what the system was designed for, where it is most likely to break. ([Chapter 4](chapters/04-datasets.md))
- **embedding**: a list of numbers produced by a model to represent a text's meaning, so that similar texts have similar numbers. ([Chapter 9](chapters/09-rag-evals.md))
- **end state**: the condition of the environment when a run finishes, such as database rows, files or passing tests. ([Chapter 10](chapters/10-agent-evals.md))
- **error analysis**: reading a sample of a system's outputs and traces to find, name, group and count what goes wrong. ([Chapter 8](chapters/08-error-analysis.md))
- **eval**: a repeatable measurement of how well an AI system does a job, made by running it on a fixed set of inputs and scoring the outputs. ([Chapter 1](chapters/01-why-evals.md))
- **eval debt**: the accumulated gap between what a team's evals measure and what its product and users actually do. ([Chapter 16](chapters/16-capstone.md))
- **eval plan**: a short written description of an eval programme stating what quality means for the product, the failure modes, datasets, scorers, gates, owners, review cadence and costs. ([Chapter 16](chapters/16-capstone.md))
- **eval programme**: everything a team does on an ongoing schedule to know whether its AI product works, including datasets, scorers, human review, gates, online measurement and their owners. ([Chapter 16](chapters/16-capstone.md))
- **exact match**: a scorer that passes only when the output is identical to the expected output. ([Chapter 3](chapters/03-first-eval.md))
- **expected output (reference answer)**: a description of what a good output is for a given input, ranging from a full ideal output to the facts it must contain. ([Chapter 2](chapters/02-vocabulary.md))
- **explicit feedback**: what users tell you when asked, such as thumbs, ratings and comments. ([Chapter 13](chapters/13-online-evaluation.md))
- **extraction**: pulling specific pieces of information out of unstructured text into named fields. ([Chapter 11](chapters/11-task-types.md))
## F

- **F1**: the harmonic mean of precision and recall, which is low when either is low. ([Chapter 5](chapters/05-code-scorers.md))
- **failure mode**: a distinct, recurring way in which a system fails, given a name and a definition. ([Chapter 8](chapters/08-error-analysis.md))
- **failure taxonomy**: the maintained list of a system's failure modes with their definitions, severities and causes. ([Chapter 8](chapters/08-error-analysis.md))
- **false positive rate and false negative rate (of a judge)**: the share of human-failed items the judge passed, and the share of human-passed items the judge failed. ([Chapter 6](chapters/06-llm-as-judge.md))
- **field-level accuracy**: the share of individual fields, across all documents, whose extracted value matches the reference; document-level accuracy is the share of documents with every field correct. ([Chapter 11](chapters/11-task-types.md))
- **fine-tuning**: further training of a base model on your own input/output examples so that it behaves more like them. ([Chapter 14](chapters/14-models.md))
- **flaky eval**: an eval whose result changes between runs when the system has not changed. ([Chapter 12](chapters/12-regression-ci.md))
- **frontier model**: one of the most capable general-purpose models available at a given time, normally reached through a provider's API. ([Chapter 14](chapters/14-models.md))
- **full eval**: the complete suite, run on a schedule or before a release. ([Chapter 12](chapters/12-regression-ci.md))
## G

- **golden set**: a small set of cases whose inputs and expected outputs experts have verified one by one, trusted enough to run on every change. ([Chapter 4](chapters/04-datasets.md))
- **graded scale**: a verdict given as a number from a range, such as 1 to 5. ([Chapter 6](chapters/06-llm-as-judge.md))
- **groundedness (faithfulness)**: the degree to which every claim in an answer is supported by the retrieved context. ([Chapter 9](chapters/09-rag-evals.md))
- **guardrail metric**: a metric that must not get worse beyond a limit while the primary metric is improved, such as latency, cost or complaints. ([Chapter 13](chapters/13-online-evaluation.md))
## H

- **hallucination**: a statement a model presents as fact that its sources do not support. ([Chapter 9](chapters/09-rag-evals.md))
- **harness**: the code that runs a task function over a set of cases, applies scorers and collects the results into a run. ([Chapter 3](chapters/03-first-eval.md))
- **held-out set**: the part of the dataset you do not tune against and run rarely, to check that improvements carry over to unseen cases. ([Chapter 4](chapters/04-datasets.md))
- **held-out test set (for training)**: examples kept out of training entirely and used only to estimate how the trained model does on unseen inputs. ([Chapter 14](chapters/14-models.md))
- **human review**: a person reading a system's output and recording a verdict on it. ([Chapter 7](chapters/07-human-review.md))
- **hybrid search**: combining keyword search and embedding search and merging their results. ([Chapter 9](chapters/09-rag-evals.md))
## I

- **implicit feedback**: what users do that indicates quality, such as edits, retries, copying, abandonment, escalation and task completion. ([Chapter 13](chapters/13-online-evaluation.md))
- **input**: what the system under test is given for one case. ([Chapter 2](chapters/02-vocabulary.md))
- **inter-annotator agreement**: a measure of how consistently different reviewers label the same items. ([Chapter 7](chapters/07-human-review.md))
- **interleaving**: mixing results from two rankers into one list for the same user and comparing which ranker's results are chosen. ([Chapter 13](chapters/13-online-evaluation.md))
## J

- **JSON**: a text format for data made of objects, arrays, strings, numbers, booleans and null. ([Chapter 5](chapters/05-code-scorers.md))
- **judge agreement**: the share of labelled items on which the judge's verdict matches the human label. ([Chapter 6](chapters/06-llm-as-judge.md))
- **judge drift**: a change in a judge's verdicts caused by a change to the judge's model or prompt, not by the system being judged. ([Chapter 6](chapters/06-llm-as-judge.md))
- **judge prompt**: the prompt given to the judge model, made of a criterion, a rubric, the material to judge and an output format. ([Chapter 6](chapters/06-llm-as-judge.md))
## K

- **key-point checklist**: a list of the points a good summary of one source must contain, written by a domain expert and used to score coverage. ([Chapter 11](chapters/11-task-types.md))
## L

- **labelling guideline**: the written instruction, with rules and worked examples, that tells reviewers how to turn an output into a label. ([Chapter 7](chapters/07-human-review.md))
- **leniency bias**: a judge's tendency to pass outputs that should fail, especially fluent ones. ([Chapter 6](chapters/06-llm-as-judge.md))
- **LLM (large language model)**: a program trained on large amounts of text that takes text as input and produces text as output by repeatedly predicting what comes next. ([Chapter 1](chapters/01-why-evals.md))
- **LLM-as-judge**: using a language model as a scorer that grades another model's output against a stated criterion. ([Chapter 6](chapters/06-llm-as-judge.md))
## M

- **macro F1**: the unweighted average of per-class F1 scores, which counts a rare class as much as a common one. ([Chapter 11](chapters/11-task-types.md))
- **metric**: a number that summarises scores, or other measurements such as cost, across a dataset. ([Chapter 2](chapters/02-vocabulary.md))
- **milestone**: an intermediate, checkable result on the way to completing a task, used for partial credit. ([Chapter 10](chapters/10-agent-evals.md))
- **model upgrade eval**: the full regression suite run against a new model version, compared per slice with the current version, before any traffic moves. ([Chapter 14](chapters/14-models.md))
- **MRR (mean reciprocal rank)**: the average over questions of 1 divided by the position of the first relevant result. ([Chapter 9](chapters/09-rag-evals.md))
- **multi-hop question**: a question whose answer requires combining facts from two or more chunks. ([Chapter 9](chapters/09-rag-evals.md))
- **multiple comparisons**: the inflation of chance findings that comes from trying many variants or slices on the same data and reporting the best. ([Chapter 15](chapters/15-statistics.md))
- **multi-turn conversation eval**: an eval that scores a whole conversation, usually generated with a simulated user, on goal completion, consistency and recovery. ([Chapter 11](chapters/11-task-types.md))
## N

- **nDCG (normalised discounted cumulative gain)**: a ranking score that sums graded relevance discounted by position and divides by the score of the ideal ordering. ([Chapter 9](chapters/09-rag-evals.md))
- **near-duplicate**: a case so similar to another that it tests the same behaviour, judged by a similarity measure and a threshold. ([Chapter 4](chapters/04-datasets.md))
- **non-determinism**: the property that the same input can produce different outputs on different calls. ([Chapter 1](chapters/01-why-evals.md))
- **normalisation**: converting the output and the expected value to a standard form before comparing, so that differences that do not matter are ignored. ([Chapter 5](chapters/05-code-scorers.md))
- **novelty effect**: a temporary change in user behaviour caused by something being new, which fades with time. ([Chapter 13](chapters/13-online-evaluation.md))
## O

- **offline evaluation**: evaluating on a fixed dataset before release, away from real users. ([Chapter 2](chapters/02-vocabulary.md))
- **online evaluation**: evaluating the system on real usage in production, without expected outputs. ([Chapter 2](chapters/02-vocabulary.md))
- **online scoring**: running code-based scorers and LLM judges on logged production traces, usually on a sample. ([Chapter 13](chapters/13-online-evaluation.md))
- **open coding**: writing a free-form note about each item before any categories exist. ([Chapter 8](chapters/08-error-analysis.md))
- **open-weight model**: a model whose weights are published, so that anyone with suitable hardware can run it. ([Chapter 14](chapters/14-models.md))
- **output cache (snapshot)**: stored model or tool outputs keyed by everything that determines them, replayed in later runs to remove noise and cost. ([Chapter 12](chapters/12-regression-ci.md))
- **output (completion)**: the text a model returns in response to a prompt. ([Chapter 1](chapters/01-why-evals.md))
- **overfitting**: when a model does well on its training examples by learning those particular examples and does worse on new inputs. ([Chapter 14](chapters/14-models.md))
## P

- **paired comparison**: comparing two systems through their per-case differences on the same cases, which removes the variation due to case difficulty. ([Chapter 15](chapters/15-statistics.md))
- **pairwise comparison**: showing a judge two outputs for the same input and asking which is better. ([Chapter 6](chapters/06-llm-as-judge.md))
- **pass rate**: the share of cases whose score is a pass. ([Chapter 2](chapters/02-vocabulary.md))
- **per-slice gate**: a gate rule applied separately to each named subset of the cases, so that an average cannot hide a broken subset. ([Chapter 12](chapters/12-regression-ci.md))
- **PII**: personally identifiable information, such as names, emails, phone numbers and order numbers, which must be removed or masked before real data is used in evals. ([Chapter 4](chapters/04-datasets.md))
- **pooled and per-case averaging**: computing a metric once from counts summed over all cases (micro-averaging), or computing it per case and taking the mean (macro-averaging). ([Chapter 5](chapters/05-code-scorers.md))
- **position bias**: a judge's tendency to favour an item because of where it appears in the prompt. ([Chapter 6](chapters/06-llm-as-judge.md))
- **power**: the probability that an eval of a given size detects a difference of a given size when that difference exists. ([Chapter 15](chapters/15-statistics.md))
- **precision**: of the items the system produced, the share that are correct: TP / (TP + FP). ([Chapter 5](chapters/05-code-scorers.md))
- **precision@k**: the fraction of the top k results that are relevant. ([Chapter 9](chapters/09-rag-evals.md))
- **primary metric**: the single metric, chosen before the test, that decides its result. ([Chapter 13](chapters/13-online-evaluation.md))
- **prompt**: the text sent to a model, including the user's input and any instructions and facts added around it. ([Chapter 1](chapters/01-why-evals.md))
- **proxy metric**: a quickly observable metric used in place of a slower or rarer outcome it is believed to track. ([Chapter 13](chapters/13-online-evaluation.md))
- **p-value**: the probability of a result at least as extreme as the one observed if there were truly no difference. ([Chapter 15](chapters/15-statistics.md))
## R

- **RAG (retrieval-augmented generation)**: answering a question by first retrieving relevant passages from your own documents and then having a model answer using those passages. ([Chapter 9](chapters/09-rag-evals.md))
- **recall**: of the items that should have been produced, the share the system found: TP / (TP + FN). ([Chapter 5](chapters/05-code-scorers.md))
- **recall@k**: the fraction of the relevant chunks for a question that appear in the top k results. ([Chapter 9](chapters/09-rag-evals.md))
- **reference-based judging**: judging an output by comparing it with supplied material such as an expected answer or a policy text. ([Chapter 6](chapters/06-llm-as-judge.md))
- **reference-free judging**: judging an output from the input and output alone, for properties such as tone that need no reference. ([Chapter 6](chapters/06-llm-as-judge.md))
- **refusal**: the system declining a request; under-refusal is complying when it should refuse, and over-refusal is refusing a legitimate request. ([Chapter 11](chapters/11-task-types.md))
- **regex check**: a scorer that passes when the output matches a regular expression, used to check format. ([Chapter 5](chapters/05-code-scorers.md))
- **regression**: a case or behaviour that used to be right and became wrong after a change. ([Chapter 1](chapters/01-why-evals.md))
- **regression suite**: a fixed, versioned set of test cases with scorers and pass rules, run on every change to detect behaviour that got worse. ([Chapter 12](chapters/12-regression-ci.md))
- **release criteria**: the conditions, agreed before results are seen, that a new version must meet in order to ship. ([Chapter 16](chapters/16-capstone.md))
- **release gate**: an automated check that blocks a change from merging or deploying unless its eval results satisfy stated rules. ([Chapter 12](chapters/12-regression-ci.md))
- **reranking**: reordering a first-stage candidate list with a slower, more accurate model before keeping the top few. ([Chapter 9](chapters/09-rag-evals.md))
- **retrieval**: the step that finds the pieces of a document collection most likely to help answer a query. ([Chapter 9](chapters/09-rag-evals.md))
- **review queue**: the ordered list of items waiting for human review, with the rule that decides which items enter it. ([Chapter 7](chapters/07-human-review.md))
- **root cause**: the earliest fault in the system that, once corrected, makes a failure stop occurring. ([Chapter 8](chapters/08-error-analysis.md))
- **ROUGE**: a family of metrics counting how many of a reference text's word sequences appear in a candidate text; it measures shared wording, not correctness. ([Chapter 11](chapters/11-task-types.md))
- **rubric**: the written rules in a judge prompt that say what counts as a pass and what counts as a fail, including the borderline cases. ([Chapter 6](chapters/06-llm-as-judge.md))
- **run comparison**: lining up two runs over the same cases to report the change in each metric and which cases were fixed or regressed. ([Chapter 3](chapters/03-first-eval.md))
- **run (experiment)**: one execution of one version of the system under test over a dataset with a set of scorers, with all outputs and scores recorded. ([Chapter 2](chapters/02-vocabulary.md))
## S

- **sample size**: the number of independent cases (*n*) an estimate is based on. ([Chapter 15](chapters/15-statistics.md))
- **sampling production traffic**: selecting a fraction of production traces for scoring or review, chosen so that the fraction represents the whole. ([Chapter 13](chapters/13-online-evaluation.md))
- **sandbox**: an isolated environment in which an agent's actions take effect without reaching real systems. ([Chapter 10](chapters/10-agent-evals.md))
- **saturated case**: a case that every recent version passes, so that it no longer distinguishes good changes from bad ones. ([Chapter 12](chapters/12-regression-ci.md))
- **schema**: a formal description of the shape a structured output must have: its fields, which are required, and their types. ([Chapter 5](chapters/05-code-scorers.md))
- **schema validation**: checking a parsed output against a schema and reporting every place it does not fit. ([Chapter 5](chapters/05-code-scorers.md))
- **score**: one scorer's verdict on one output, normally a number from 0 to 1 with a name and a reason. ([Chapter 2](chapters/02-vocabulary.md))
- **scorer (grader)**: a function, model or person that judges one output, usually against its case, and returns a score. ([Chapter 2](chapters/02-vocabulary.md))
- **self-hosted model**: a model you run on infrastructure you control, paying for hardware instead of per token. ([Chapter 14](chapters/14-models.md))
- **self-preference bias**: a judge's tendency to rate text from its own or a closely related model more favourably. ([Chapter 6](chapters/06-llm-as-judge.md))
- **shadow traffic**: copies of real requests sent to a new version whose outputs are logged and scored but never shown to users. ([Chapter 13](chapters/13-online-evaluation.md))
- **simulated user**: a model that plays the user in a multi-turn eval, following a persona and a goal. ([Chapter 10](chapters/10-agent-evals.md))
- **single-step evaluation**: testing one decision by giving the agent a fixed state and checking its next action. ([Chapter 10](chapters/10-agent-evals.md))
- **smoke eval**: a small, fast subset of the suite run on every change to catch obvious breakage. ([Chapter 12](chapters/12-regression-ci.md))
- **standard error**: the standard deviation of an estimate, the typical distance between the measured value and the true one. ([Chapter 15](chapters/15-statistics.md))
- **statistical significance**: the convention of calling a result real when its p-value is below a pre-chosen threshold, usually 0.05. ([Chapter 15](chapters/15-statistics.md))
- **step**: one pass of the agent loop: a tool call and the result it returned. ([Chapter 10](chapters/10-agent-evals.md))
- **stratified split**: a split made separately inside each group of cases so that both parts keep the same mix of groups. ([Chapter 4](chapters/04-datasets.md))
- **structured output**: model output in a machine-readable format with named fields and types, usually JSON. ([Chapter 5](chapters/05-code-scorers.md))
- **summarisation**: producing a shorter text that keeps what matters from a longer one. ([Chapter 11](chapters/11-task-types.md))
- **synthetic data**: eval inputs (and sometimes expected outputs) written by a model instead of taken from real use. ([Chapter 4](chapters/04-datasets.md))
- **system prompt**: the developer-written part of the prompt holding the standing instructions, the same for every request. ([Chapter 2](chapters/02-vocabulary.md))
- **system under test**: the exact combination of model, prompt and surrounding code that an eval measures. ([Chapter 1](chapters/01-why-evals.md))
## T

- **tag / slice**: a tag is a label on a case describing what kind of case it is, and a slice is the subset of cases sharing a tag, on which a metric can be computed separately. ([Chapter 3](chapters/03-first-eval.md))
- **task completion**: the share of runs whose end state meets the task's success condition. ([Chapter 10](chapters/10-agent-evals.md))
- **task function**: a function that takes one case's input, runs the system under test and returns its output. ([Chapter 3](chapters/03-first-eval.md))
- **test case**: one example to evaluate on, made of an identifier, an input and usually an expected output. ([Chapter 2](chapters/02-vocabulary.md))
- **threshold**: a value a metric must reach for a gate to pass; absolute when it is a fixed number, relative when it is defined against a baseline. ([Chapter 12](chapters/12-regression-ci.md))
- **token**: the unit of text a model reads and writes, roughly three to four characters of English, and the unit providers bill in. ([Chapter 2](chapters/02-vocabulary.md))
- **tolerance**: the allowed absolute or relative difference between a number in the output and the expected number. ([Chapter 5](chapters/05-code-scorers.md))
- **tolerance band**: the amount by which a metric may fall below its baseline before the gate fails, set a little wider than the measurement's noise. ([Chapter 12](chapters/12-regression-ci.md))
- **tool**: a function exposed to a model, with a name, a description and typed parameters, that the model can ask to have run. ([Chapter 10](chapters/10-agent-evals.md))
- **tool call**: a model's structured request to run one tool with specific arguments. ([Chapter 10](chapters/10-agent-evals.md))
- **top-k**: the k highest-ranked chunks a search returns for a query. ([Chapter 9](chapters/09-rag-evals.md))
- **trace**: the recorded detail of one execution of the system, covering each step's input, output, timing and token counts. ([Chapter 2](chapters/02-vocabulary.md))
- **trace review**: reading traces step by step to judge what the system did and where it went wrong. ([Chapter 8](chapters/08-error-analysis.md))
- **train/validation/test split**: dividing data into a part to learn from, a part to tune on and a part to report on; in eval work the dev set is the validation part and the held-out set is the test part. ([Chapter 4](chapters/04-datasets.md))
- **trajectory**: the full ordered record of an agent run: the task, every step and the final message. ([Chapter 10](chapters/10-agent-evals.md))
- **trial**: one of several repeated runs of the same task from the same starting state. ([Chapter 10](chapters/10-agent-evals.md))
- **true negative rate (of a judge)**: of the items people failed, the share the judge also failed. ([Chapter 6](chapters/06-llm-as-judge.md))
- **true positive, false positive, false negative**: an item correctly listed, an item listed that should not be, and an item that should be listed and is missing. ([Chapter 5](chapters/05-code-scorers.md))
- **true positive rate (of a judge)**: of the items people passed, the share the judge also passed. ([Chapter 6](chapters/06-llm-as-judge.md))
## U

- **unit of randomisation**: the thing assigned to a variant (user, account, session or request). ([Chapter 13](chapters/13-online-evaluation.md))
## V

- **variance**: a measure of how spread out values are, the average squared distance from their mean. ([Chapter 15](chapters/15-statistics.md))
- **verbosity bias**: a judge's tendency to rate longer answers higher regardless of quality. ([Chapter 6](chapters/06-llm-as-judge.md))
- **vibe check**: judging a system by trying a few inputs by hand and deciding the outputs look good, with no fixed inputs and no record. ([Chapter 1](chapters/01-why-evals.md))
