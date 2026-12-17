# Data

## `splice_junction.csv` — the primary benchmark

Parsed from the UCI Machine Learning Repository, *Molecular Biology
(Splice-junction Gene Sequences)*. Each record is a 60-nucleotide window of
primate genomic DNA centred on a candidate junction, with the boundary falling
between positions 30 and 31.

| Property | Value |
| --- | --- |
| Records | 3,190 |
| Length | 60 nucleotides, uniform |
| Classes | `EI` donor (767), `IE` acceptor (768), `N` neither (1,655) |
| Alphabet | DNA, with a small number of IUPAC ambiguity codes (`N`, `D`, `R`, `S`) |

The ambiguity codes and the 185 duplicate sequences are **left in place on
purpose**. The ingestion layer reports them as quality flags rather than
silently repairing them, which is the behaviour the project argues for.

Columns: `id,sequence,label`.

### Regenerating it

`scripts/prepare_data.py --arff path/to/splice.arff` rebuilds this file from an
original download. The parsed CSV is committed so the project runs offline.

## Bringing your own data

Any labelled sequence collection works. Drop a file in here and point the app at
it, or paste it into the dashboard:

```
python run.py --data data/my_sequences.csv
```

Accepted shapes, all detected rather than declared:

- **FASTA** with the label in the header: `>seq1 |DONOR`
- **CSV / TSV** with a sequence column and a label column, in any order, with or
  without a header row

The ingestion layer detects the alphabet (DNA, RNA or protein), infers which
column holds sequences and which holds labels, normalises variable lengths to
the median, and reports a profile before anything is trained.
