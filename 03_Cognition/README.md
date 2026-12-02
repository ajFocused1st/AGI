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

### Measured on `10_Benchmarks/Datasets/reasoning_v1`

13 questions on corrections asked plainly, composition, what-if and why/what-not; see that
folder's README.
