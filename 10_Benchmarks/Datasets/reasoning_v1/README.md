# Reasoning Answer Key v1

The Veyra and Bramble documents together, with 13 questions that need more than finding one
passage. It measures the reasoning layer (`03_Cognition`):

- **correction-plain** (1-4): asked without "final" or "corrected"; the engine must find the
  correction itself and prefer it over the superseded figure.
- **composition** (5-8): facts from several places combined into one result.
- **what-if** (9-10): a result recomputed with one fact changed.
- **why / what-not** (11-13): a cause, and what a record does not establish.

Run from `11_Projects/OperatorResearchEngine`:

```
python -m operator_research_engine.answer_key check reasoning_v1
python -m operator_research_engine.answer_key run reasoning_v1 --config configs/real.yaml --runs 1
```

Generalization rule: don't tune the runtime against these names or phrasings. A fix only counts if
it would help on documents the engine has never seen.
