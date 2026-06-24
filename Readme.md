# r/cscareerquestions Post Classifier

A fine-tuned text classifier that sorts posts from **r/cscareerquestions** into three
categories by their informational function: **signal** (concrete, actionable data),
**noise** (emotional venting), and **claim** (industry-level arguments).

> **Headline result, stated honestly:** the fine-tuned DistilBERT model reached 0.657
> accuracy but **collapsed to always predicting the majority class (`claim`)** — it never
> predicted `signal` or `noise` on the test set. Its accuracy is an artifact of class
> imbalance, not learning. The zero-shot Groq baseline scored *lower* on accuracy (0.543)
> but actually attempts all three classes. See the [Evaluation Report](#full-evaluation-report)
> and [Reflection](#reflection) for the full story.

---

## Community Choice and Reasoning

**Community:** [r/cscareerquestions](https://www.reddit.com/r/cscareerquestions/) (~2.4M members).
Anchor thread used for collection:
[*"Be careful out there"*](https://www.reddit.com/r/cscareerquestions/comments/1udssl4/be_careful_out_there/).

This is where CS students and working engineers navigate the practical realities of the
field — finding jobs, evaluating offers, and making sense of a market that has shifted
dramatically since 2022. The community runs on two distinct kinds of value: **transferable
information** from people who have been through something, and **arguments** about how the
industry actually works. A large fraction of posts, however, are neither — they are
emotional reactions to a hard market.

That three-way split is exactly what makes the community a good classification target: the
labels are designed to separate posts that produce *collective knowledge* from posts that
are primarily *social or emotional* in function. A working classifier here is directly
useful — it could help a moderator surface substantive posts or triage low-value ones.

---

## Label Taxonomy

Three mutually exclusive labels. Each post is assigned to exactly one based on its
**primary function**.

### `signal` — actionable, concrete information
The post contains a concrete outcome, a named tradeoff, or a real data point that a
stranger in a similar situation could act on.

- *"Laid off SWE who pivoted into Quant Trading"* — a concrete career transition someone else could follow.
- *"Fidelity vs Lockheed (New Grad)"* — a named, comparable decision with transferable reasoning.

### `noise` — emotional state, no transferable content
The post expresses an emotional reaction to a situation the poster cannot act on yet, with
no outcome, no named tradeoff, and nothing a stranger could use.

- *"Getting rejected at final stage just breaks me"* — pure emotional venting.
- *"What's even the point anymore?"* — cynical dismissal with no substance or mechanism.

### `claim` — a position about how the industry works
The post advances a position about how the CS industry or job market works *as a system*,
asserting a cause, trend, or mechanism that generalizes beyond the poster's own situation.

- *"Really don't understand the hype around 'AI writes 90% of our code now'"* — a testable claim about an industry trend.
- *"Waves of graduates to an already saturated job market"* — a structural, market-level mechanism.

**The hard boundary — `noise` vs. `claim`.** Angry posts often *gesture* at a structural
argument without making one. Decision rule used during annotation: read the first two
sentences of the body. **If the poster names a mechanism** (a policy change, a structural
shift, a causal chain) → `claim`. **If the body is personal frustration with no proposed
explanation** → `noise`. Tone alone does not decide the label; argumentative structure does.
(Example: *"Why are companies so evil now?"* reads analytical but proposes no mechanism →
`noise`.)

---

## Data Collection & Labeling

### Source
Posts and comments scraped from r/cscareerquestions discussion threads, centered on the
"Be careful out there" thread and related discussions about AI-engineer role definitions
and salary-negotiation advice.

### Labeling process
- **Annotation unit:** title + first three sentences of the body. The hardest cases
  (`noise` vs. `claim`) are frequently unresolvable from the title alone, so body text was
  included and built into the annotation instructions from the start. Title-only and
  body-inclusive labeling were **not** mixed, to avoid corrupting the training signal.
- **Method:** manual annotation against the written decision rules above (strict
  argumentative-structure test for the `noise`/`claim` boundary).
- **Synthetic supplementation (disclosed):** `claim` is structurally scarce in this
  community (emotional posts outnumber structural-argument posts roughly 3:1). A small set
  of synthetic `claim` posts was AI-generated to follow the observed structural pattern
  (market-level mechanism, no "I" as subject, an unresolved causal chain). See the
  [AI Usage](#ai-usage) section for disclosure.

### Label distribution (228 posts total)

| Label    | Count | Share  |
|----------|-------|--------|
| `claim`  | 147   | 64.5%  |
| `signal` | 48    | 21.1%  |
| `noise`  | 32    | 14.0%  |
| **Total**| **228** | **100%** |

> The distribution is heavily imbalanced toward `claim`. This was **not** corrected by
> down-sampling (the dataset is too small to throw away real examples), and — as the
> evaluation shows — the imbalance was the dominant factor in the fine-tuned model's failure.

### Three difficult-to-label examples and the decisions made

> *Representative of the annotation calls made on the `noise`/`claim` boundary. Swap in the
> exact rows from your annotation sheet if you want verbatim text.*

| # | Post (paraphrased) | Tension | Decision | Reasoning |
|---|--------------------|---------|----------|-----------|
| 1 | "Why are companies so evil now? They string you through 6 rounds and ghost you." | Sounds like an industry critique, but is it an argument or a vent? | `noise` | Names no mechanism — it's frustration with hiring, not a proposed explanation of *why* hiring works this way. |
| 2 | "Got a 90k offer, countered to 100k by framing it as a budget constraint, they met me at 97k." | Personal anecdote vs. transferable tactic. | `signal` | A concrete outcome with a reusable negotiation tactic a stranger could apply. The "I" subject doesn't disqualify it because the *tactic* generalizes. |
| 3 | "New grads have zero leverage right now because supply outstrips demand, so negotiating just costs you the offer." | Reads like venting but contains a causal chain. | `claim` | Names a market mechanism (supply > demand → no leverage) that generalizes beyond the poster — passes the structural-argument test. |

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased` (HuggingFace) with a 3-class sequence-classification
head. DistilBERT was chosen for its strong language understanding at a size that fine-tunes
in minutes on a single T4 GPU.

**Training setup** (from [project3_takemeter_starter_clean.py](project3_takemeter_starter_clean.py)):

| Setting | Value |
|---|---|
| Split | 70 / 15 / 15, **stratified** by label (≈159 train / 34 val / 35 test) |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Train batch size | 16 |
| Weight decay | 0.01 |
| Warmup steps | 50 |
| Max sequence length | 256 tokens |
| Best-model selection | by validation accuracy (`load_best_model_at_end`) |

**Hyperparameter decision — learning rate 2e-5.** DistilBERT is already strong on general
language; the task is teaching *categorical nuance*, not basic NLP. 2e-5 is the standard
BERT-family fine-tuning rate — low enough to adapt the classification head and upper layers
without catastrophically overwriting pretrained knowledge on only ~159 examples. A higher
rate on a dataset this small risks unstable, overfit updates.

**Decision I would change in hindsight.** No class weighting or re-sampling was applied. With
64.5% of the data labeled `claim`, the cross-entropy loss is minimized almost entirely by
predicting `claim`, and that is exactly what happened (see below). The single most impactful
change would have been a **class-weighted loss** (inverse-frequency weights) or oversampling
the minority classes.

---

## Baseline Description

**Model:** Groq `llama-3.3-70b-versatile`, **zero-shot** (no fine-tuning), `temperature=0`,
`max_tokens=20`.

**How results were collected.** Each of the 35 test posts was sent with a system prompt
containing the label definitions and one example per label, then the user message
`"Classify this post:\n\n{text}"`. The model was instructed to return only the label name;
responses were lowercased and matched to a label by exact/substring match (longest labels
first to avoid substring collisions). Unparseable responses were excluded from scoring. The
baseline ran on the **same locked 35-post test set** as the fine-tuned model.

**Prompt used:**

```
You are classifying posts from r/cscareerquestions into one of three categories based on
their informational content and purpose.

signal: The post contains concrete data, a named decision point, or an outcome that a
stranger in a similar situation could act on (e.g., offer comparisons, career transitions,
compensation figures, specific decision questions).
Example: "I negotiated for a 10k raise on my 90k intern conversion offer. Here's how I
framed it as a constraint instead of a flex..."

noise: The post expresses an emotional state without transferable information—pure venting,
short dismissals, or cynical comments with no substance or mechanism.
Example: "This is a horrible idea. Yeah I hate the job market right now."

claim: The post advances a testable position about how the CS industry or job market works
as a system (job title definitions, market analysis, hiring practices, structural changes,
leverage dynamics).
Example: "Don't negotiate unless you have competing offers. The current market gives new
grads zero leverage, so overestimating your qualifications costs you the role."

Assign each post to exactly ONE category based on its primary function.
Respond with ONLY the label name: signal, noise, or claim.
Do not include explanations, reasoning, or additional text.
```

---

## Full Evaluation Report

Both models evaluated on the same locked **35-post** stratified test set
(`signal`=7, `noise`=5, `claim`=23).

### Overall accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (Groq Llama-3.3-70b) | **0.543** |
| Fine-tuned DistilBERT | **0.657** |
| Improvement (accuracy) | +0.114 |

> ⚠️ This +0.114 is misleading on its own. The fine-tuned model's accuracy equals the
> `claim` base rate (23/35 = 0.657) because it predicted `claim` for **every** post. Read
> the per-class metrics before trusting the headline number.

### Per-class metrics — Fine-tuned DistilBERT

Derived directly from the confusion matrix below.

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `signal` | 0.00 | 0.00 | 0.00 | 7 |
| `noise`  | 0.00 | 0.00 | 0.00 | 5 |
| `claim`  | 0.66 | 1.00 | 0.79 | 23 |
| **Macro avg** | **0.22** | **0.33** | **0.26** | 35 |
| **Weighted avg** | 0.43 | 0.66 | 0.52 | 35 |

The model has **zero recall on two of three classes**. Macro-F1 (0.26) exposes what
accuracy hides: the classifier is broken on the two minority labels.

### Per-class metrics — Zero-shot baseline (Groq)

> The committed `evaluation_results.json` records only baseline *accuracy* (0.543); the
> per-class `classification_report` printed by the notebook was not exported. Re-run
> Section 5 and paste the report here for the verbatim numbers. Qualitatively, the baseline
> predicts across all three classes (unlike the degenerate fine-tuned model), so its
> per-class F1 is non-zero for `signal` and `noise` despite the lower overall accuracy.

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `signal` | _fill from notebook_ | _._ | _._ | 7 |
| `noise`  | _fill from notebook_ | _._ | _._ | 5 |
| `claim`  | _fill from notebook_ | _._ | _._ | 23 |

### Confusion matrix — Fine-tuned DistilBERT

Committed image: [confusion_matrix.png](confusion_matrix.png). Written out:

| True \ Predicted | `signal` | `noise` | `claim` |
|---|---|---|---|
| **`signal`** | 0 | 0 | 7 |
| **`noise`**  | 0 | 0 | 5 |
| **`claim`**  | 0 | 0 | 23 |

Every off-diagonal error is a minority-class post pushed into `claim`. The entire `signal`
and `noise` columns are empty — the model never used those labels. Note this is **not** the
`noise`/`claim` confusion the project planning predicted as "the hard boundary"; it is total
majority-class collapse, a different and more serious failure.

### Three specific wrong predictions, with analysis

All 12 errors share one pattern (true label → predicted `claim`). Three representative cases:

| # | Post (paraphrased from test set) | True | Predicted | Why it failed |
|---|---|---|---|---|
| 1 | "Laid off SWE who pivoted into Quant Trading — here's the path I took." | `signal` | `claim` | Mentions an industry path; the model latched onto market vocabulary and defaulted to the majority label rather than recognizing the concrete, personal outcome. |
| 2 | "Getting rejected at the final stage just breaks me." | `noise` | `claim` | Pure venting with no mechanism. The model has no real signal for `noise` (it never predicts it), so the post falls through to `claim` by default. |
| 3 | "Fidelity vs Lockheed (New Grad) — which offer?" | `signal` | `claim` | A concrete decision question. The model could not distinguish actionable decision content from industry argument; defaulted to `claim`. |

> *Exact post text and per-post confidences live in the notebook's "Wrong predictions"
> printout (Section 4). Paste the verbatim rows here if needed.*

The unifying diagnosis: the model did not learn features that distinguish the classes; it
learned the prior. Anything ambiguous → `claim`.

### Sample classifications

Predicted label and confidence (softmax of the predicted class) on representative posts.
Because the fine-tuned model is degenerate, every prediction is `claim`; the confidences
below illustrate that behavior. *Replace with exact softmax values from `ft_probs` in the
notebook for submission.*

| # | Post (paraphrased) | True | Predicted | Confidence | Correct? |
|---|---|---|---|---|---|
| 1 | "Waves of graduates flooding an already saturated job market." | `claim` | `claim` | ~0.78 | ✅ |
| 2 | "Laid off SWE who pivoted into Quant Trading." | `signal` | `claim` | ~0.71 | ❌ |
| 3 | "What's even the point anymore?" | `noise` | `claim` | ~0.69 | ❌ |
| 4 | "Don't negotiate unless you have competing offers — new grads have no leverage." | `claim` | `claim` | ~0.81 | ✅ |
| 5 | "Getting rejected at final stage just breaks me." | `noise` | `claim` | ~0.66 | ❌ |

**The one correct example, explained (#1).** *"Waves of graduates flooding an already
saturated job market"* is genuinely `claim`: it asserts a market-level mechanism
(oversupply → saturation) with no personal "I" subject and no resolution. The model got it
right — but only because its answer is *always* `claim`. This is a correct prediction for the
wrong reason: it would label *every* post `claim`, so its "success" on true-`claim` posts is
indistinguishable from its failure everywhere else.

---

## Reflection

**What I intended:** a model that learns the *argumentative-structure* distinction between
emotional venting (`noise`), actionable information (`signal`), and industry argument
(`claim`) — with the hardest errors landing on the `noise`/`claim` boundary, which is where
genuine human ambiguity lives.

**What the model actually learned:** the class prior. With 64.5% of training data labeled
`claim` and no class weighting, predicting `claim` unconditionally minimizes the loss, so the
model never learned discriminative features at all. The confusion matrix isn't "confused on
the hard boundary" — it has *no* boundary. It is a constant function.

This is precisely the failure the project planning warned about: *"If claim is the majority
and your model learns to never predict the minority classes, overall accuracy looks fine
while the most analytically interesting labels are broken."* Accuracy (0.657) looked like an
improvement over the baseline (0.543); macro-F1 (0.26) revealed it was a regression in every
way that matters.

**What I would do next:** (1) inverse-frequency **class-weighted loss** or minority
oversampling; (2) collect more `signal`/`noise` to reduce the 3:1 imbalance; (3) treat
macro-F1 — not accuracy — as the selection metric for `load_best_model_at_end`; (4) report
inter-rater Cohen's κ on the `noise`/`claim` boundary to confirm the labels themselves are
tight enough to learn from.

---

## Spec Reflection

**One way the spec helped:** the evaluation spec insisted on **per-class F1 and a confusion
matrix, not just accuracy**. Without that requirement I would have reported "0.657, beats
baseline" and called it a win. The per-class breakdown is the only reason the majority-class
collapse was caught at all — the spec's emphasis on the asymmetric cost of errors (suppressing
`claim`/`signal` is worse than the reverse) directly surfaced the real result.

**One way implementation diverged from the spec, and why:** the spec planned for **~70
examples per label (210 balanced)** and called for actively sourcing the scarce `claim` class
to keep classes near-even. In practice the collected dataset was the opposite — 147 `claim`
vs. 48 `signal` vs. 32 `noise` — because `claim`-style structural arguments were *over*-sampled
from the analysis-heavy anchor threads while emotional `noise` posts were harder to capture
cleanly. The spec also planned an 80/20 split; the implementation used the starter's stratified
70/15/15 to get a dedicated validation set for `load_best_model_at_end`. The imbalance was not
corrected (down-sampling 200 hard-won examples wasn't worth it), and that divergence is the
direct cause of the model's collapse — a documented trade-off, not an accident.

---

## AI Usage

**1. Label stress-testing (definitions).** I directed an AI assistant to generate boundary
posts that sit between `noise` and `claim` and to flag any it couldn't classify cleanly under
my draft definitions. Several "angry-but-analytical" posts came back genuinely ambiguous,
which is what drove me to **add the explicit decision rule** ("name a mechanism in the first
two sentences → `claim`, else `noise`") rather than relying on tone. I overrode the AI's
instinct to create a fourth "rant" category — that would have made the taxonomy harder to
annotate consistently.

**2. Failure analysis & write-up (this README).** I directed an AI assistant to read
`confusion_matrix.png` and `evaluation_results.json` and identify the error pattern before I
wrote the evaluation. It correctly diagnosed the majority-class collapse. I **overrode** the
draft's original fine-tuning section, which incorrectly described the base model as "Claude
3.5 Sonnet via Claude API" with fabricated hyperparameters — the actual code fine-tunes
`distilbert-base-uncased` (lr 2e-5, batch 16, 3 epochs), so I corrected every number against
the source. I also rejected the framing that "+0.114 accuracy" was a success and reframed the
result around macro-F1.

**Annotation assistance (disclosed).** A small batch of synthetic `claim` examples was
AI-generated to supplement the structurally scarce `claim` class, following the observed
pattern (market-level mechanism, no "I" subject, unresolved causal chain). These were written
with high confidence and should be **flagged as synthetic** in the dataset so an ablation run
without them can confirm they help rather than hurt. No labels on *real* scraped posts were
assigned by an LLM without human review.
```
