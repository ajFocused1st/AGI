# Cognition

Contains research and reusable implementations for cognitive processes.

## `agi_cognition`: reasoning the software does itself

The aim is reasoning you can audit: each model step stays small (read one passage, name one
value), and the structure, bookkeeping and checking are done by software whose every step is
recorded.

### Corrections (`corrections.py`)

Records are corrected by later notices, not edited. `find_corrections` reads any text for:

- "<old> ... withdrawn and replaced by <new>", "changed / corrected ... from <old> to <new>"
- "the earlier / preliminary / provisional figure of <old> ... superseded / must not be used"
- "corrected / revised / accepted final ... <new>", "... down to <new>" (in a correction sentence)
- change-log table rows with Old / New (Previous / Current, Before / After) columns

Years and calendar days are never read as corrections. Used by:

- the runtime: the answer step is told which figures were replaced (`corrections_found`), and
  when a figure found looks provisional ("preliminary", "quote", "draft") one extra search looks
  for its correction;
- the grader: `current_figure_reported` fails an answer that reports a superseded figure as
  current (questions about the change, or what-if questions, are exempt).

### Composition (`composition.py`)

A calculation over several document facts ("the total cost of the order") is composed from
named blanks:

1. the model writes a formula with blanks and a search for each (`read_plan` checks it: only
   blank names, numbers and + - * / ( ), every blank used, at most six);
2. the software searches for each blank;
3. the model names each blank's value and the passage stating it;
4. `verify_slot` keeps a value only if that passage contains it;
5. `expression_for` fills the formula, and the calculator computes it as citable evidence.

Any failure leaves the run on its usual path. Switched on by `planning.compose_calculations` in
the project config.

### Alternative routes (runtime, `try_alternatives`)

When an answer fails its checks and its repair fails too, the runtime tries one more route
before showing passages instead: a wider reading of the files behind the best passages (a
snippet often stops just before the answer) and a search for the question's distinctive
words. The model answers once more; that answer is kept only if it passes its checks.
Switched on by `planning.try_alternatives`.

### Confidence (`confidence.py`)

`assess` turns what a run did into high / medium / low with reasons. Low: failed checks,
passages shown instead of an answer, or nothing cited. Medium: partly verified, a later
attempt rather than the first, web snippets only, or a claim that something is absent.
High: a direct pass with cited documents or a tool-computed figure. The runtime records it in
each run log (`metadata.confidence`); the console and command line show it; the answer-key
runner reports how often each level is right (calibration).

### Measured on `10_Benchmarks/Datasets/reasoning_v1`

13 questions on corrections asked plainly, composition, what-if and why/what-not; see that
folder's README.
