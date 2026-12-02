# Compute

`agi_compute`: exact arithmetic, so a model never has to work a number out itself.

- [calculator.py](src/agi_compute/calculator.py): `calculator` - arithmetic only, on a restricted syntax tree.
- [table_calculate.py](src/agi_compute/table_calculate.py): `table_calculate` - sum, count, average, min and max over spreadsheet or CSV rows, with filters; leaves subtotal rows out.

Running code (Python, notebooks) is not computation of this kind: it belongs in `Python/` and `Sandboxes/`.
