# CALITRA dataset

Data and analysis scripts for the paper *How Many Links to Propose? Ranking and Thresholds in Traceability Link Recovery*. The study evaluates traceability link recovery on 13 Java projects (1,691 requirements and issues, 13,927 candidate classes and 8,245 aligned reference links) and on jEdit 4.3 as an issue-to-file transfer case.

The repository contains the supplementary material, the benchmark inventory, the jEdit reference set, the coded literature table, the numerical inputs of the analyses, the scripts that compute the results, and the result files behind the paper's tables and figures. The benchmark artifacts themselves are not redistributed; `benchmarks/projects.csv` gives the source of each one.

## Contents

| Path | Contents | Paper |
|---|---|---|
| `supplementary-material.pdf` | Supplementary material | Sections S1–S24 |
| `benchmarks/` | Project inventory; jEdit 4.3 issue–file reference set and the script that rebuilds it | Section 4.1 |
| `literature-audit/` | Coding of 33 traceability link recovery studies with supporting passages, the coding protocol and the summary counts | Section 1, Section S1 |
| `common-pool/` | Common-pool study: dated analysis plan, scripts, per-project inputs and results (`results/`), and the analyses on its fixed rankings (`fixed-rankings/`): threshold headroom, length-matched split, count signals, calibration, warm-start and feedback thresholds, budget allocation, query groups, cost-sensitive Top-k selection and scorer reversals | RQ2–RQ4, Sections S3, S4, S6 and S7 |
| `native-pools/` | Inputs and results of the headroom and length-matched analyses on each scorer's native candidate pool | Section S4 (Table S20) |
| `nomination/` | Scorer-specific nomination study: design, scripts, per-project grids and results | Section S8 |
| `llm-case/` | Language-model case study: prompts, evaluation inputs, request–reply logs, scripts and results | Sections 4.9 and 5.5, Section S5 |
| `method-comparison/` | Held-out selection rules, nine-scorer comparison, paired transfer, score profiles and the 57 archived configurations | RQ1, Section S22 |
| `calitra-configuration/` | CALITRA's paired project results, equivalence margins, leave-one-project-out tuning, half-batch runs and running times | Section S9 |

Result files are CSV with a header row unless noted. Means give projects equal weight and queries equal weight within a project.

## Running the analyses

The scripts were run with Python 3.12, NumPy 1.26, SciPy 1.12, pandas 2.2 and Matplotlib 3.9 (`requirements.txt`). With these versions they reproduce the released result files up to floating-point rounding. Install the requirements from the repository root, and run each group of commands from the folder named in its comment.

```sh
python -m pip install -r requirements.txt

# literature-audit/: summary-counts.csv
python summarize.py

# common-pool/: factorial study, checks, analyses on the fixed rankings and the two result figures
unzip -q results/project-inputs.zip -d /tmp/project-inputs
python analyse.py /tmp/project-inputs results
python validate.py
unzip -q fixed-rankings/numeric-inputs.zip -d /tmp/numeric-inputs
python fixed_rankings.py /tmp/numeric-inputs
python fixed_rankings_check.py /tmp/numeric-inputs
python assignment.py fixed-rankings > fixed-rankings/assignment.csv
python coverage.py
python headroom.py fixed-rankings/numeric-inputs.zip results/factorial.npz fixed-rankings
python headroom.py ../native-pools/inputs/heads.zip ../native-pools/inputs/maps.npz ../native-pools/results
python figures.py figures

# nomination/
unzip -q results/project-grids.zip -d /tmp/project-grids
python summarize.py /tmp/project-grids results

# llm-case/
python analyze.py
python count_baseline.py inputs/evaluation.jsonl raw/requests-responses.jsonl results/count-baseline.csv
python repeat_primary.py
```

The numerical inputs (`project-inputs.zip`, `numeric-inputs.zip`, `heads.zip`, `maps.npz` and `project-grids.zip`) hold candidate scores in rank order, pool sizes, cumulative reference hits and per-project operating-point grids; they contain no source code or requirement text. They were computed from each scorer's retrieval scores on the benchmarks. The entry points of `common-pool/run.py` and `nomination/experiment.py` produced `project-inputs.zip` and `project-grids.zip`; running them requires the CALITRA implementation and the per-project feature matrices, which are not included. `method-comparison/` and `calitra-configuration/` were computed directly from those scores and contain results only.

## Benchmarks

`benchmarks/projects.csv` has one row per project. `evaluation` separates the 13 main projects from the jEdit transfer case. `query_unit` and `candidate_unit` give the artifact types, and `queries`, `candidates` and `aligned_reference_links` give the counts. The `native_` columns give query-averaged precision, recall and F1 of CALITRA-24 under its default selector, and `ranking_map` covers the complete ranking. `benchmark_url` and `companion_url` point to the upstream sources. `reference_file` names the reference file, and `reference_sha256` is its SHA-256 checksum. `reference_hash_scope` states what the checksum covers: the upstream reference file before alignment for the main projects, and `gold.json` for jEdit.

| Projects | Where to obtain the evaluated artifacts |
|---|---|
| albergate, eANCI, eTour, iTrust, smos | Follow each row's `benchmark_url` to the pinned [FTLR release](https://github.com/tobhey/finegrained-traceability/tree/197cf2f395e9e90636436f30d6383465cb9e9f63/datasets). Read requirements from `req/` and Java files recursively from `code/`. Use the reference file named in the row, including the English reference for eTour and the Italian reference for smos. |
| Derby, Drools, Maven, Pig, Seam2, Infinispan, Groovy, Dronology | Each row's `benchmark_url` opens the project folder in the authors' Google Drive release ([HGNNLink instructions](https://github.com/ZZYG0g0g0/HGNNLink/tree/68d81973cf3c9ac97a0d5bd20152788659ee6bdf)). Use the requirement files in `uc/` and the Java files in `cc/`, and match their filenames to the two columns of `true_set_uc_cc.txt`. |
| jEdit 4.3 | `benchmarks/jedit/gold.json` contains the file-level reference set. The issue descriptions and method-level links come from [TraceLab-CDK](https://github.com/CoEST/TraceLab-CDK/tree/ac31e1f248ac2361dd75ab0843d9ffec796ee555/TraceLab-CDK/Datasets/jEdit4.3), and the candidate files from the [jEdit 4.3 source archive](https://sourceforge.net/projects/jedit/files/jedit/4.3/jedit4.3source.tar.bz2/). |

`gold.json` lists the 150 issue IDs in `requirement_names` and the 449 candidate paths in `code_names`. For the issue at position `i`, `links[i]` lists its reference files by path relative to the jEdit source root. There are 300 issue–file pairs. `rebuild_links.py` maps each of the 748 issue–method links in TraceLab-CDK to the Java file that declares the method's top-level type, and keeps each file once per issue. To rebuild the set, obtain the TraceLab-CDK revision and the jEdit source archive linked above, extract the archive, and run the following from `benchmarks/`. The first argument is the directory that contains `GoldSets/`, and the second is the extracted `jEdit/` directory that contains `org/`. The script checks the result against the SHA-256 in `projects.csv` before writing it.

```sh
python -m pip install javalang==0.13.0
python jedit/rebuild_links.py /path/to/TraceLab-CDK/Datasets/jEdit4.3 /path/to/jEdit rebuilt-gold.json
```

## Common-pool study

`analysis-plan.md` is the dated plan for the common-pool study (SHA-256 `0c4817d3d362739c447398f5d5d1d9109b024b44fe7c3c74d46583f09788efcb`). In `results/`, `factorial.npz` holds the axis labels and all 158 operating choices per project and cell. Model axes are level, scorer and transformation. Metrics are ordered as length, precision, recall, F1, false positives and false negatives, and the expected budgets are 1, 3, 5, 10 and 20 links per query. `stops.csv.gz` gives the operating point that each rule selects in each project. `planned-tests.csv` gives the four planned test families with intervals, favorable project counts, A12, and raw and Holm-adjusted p-values, and `tost-sensitivity.csv` repeats the equivalence tests at two further margins. `mixed.csv` gives the query-level random-intercept model, `length-reference.csv.gz` the correlations between list length and reference count, `cost-folds.csv` and `cost-ratios.csv` the held-out costs of the cost-sensitive selection, and `reversals.csv.gz`, `one-factor-flips.csv` and `archive.csv` the MAP–F1 order reversals.

## Language-model case study

`inputs/prompts.jsonl` holds the model-facing input of each query: the query text and ten candidate class descriptions under neutral IDs, in shuffled order. `inputs/evaluation.jsonl` holds the evaluation mapping: CALITRA's ten-candidate shortlist (`native`), the reference candidates in it (`correct`), the reference and CALITRA counts, and the class name of each candidate label. `inputs/manifest.json` gives per-project counts and the SHA-256 of both files. `raw/requests-responses.jsonl` logs every request to GPT-6.1 Sol through the Codex CLI with the reply, the CLI's turn events and token usage, and `variant` marks the primary and alternate prompts. `raw/repeat-primary.jsonl` logs the repeated primary run. The logs omit the CLI's own diagnostic output (standard error and its warning and reconnection events), which the analysis does not use. `run_llm.py` is the inference runner; with the released logs every request is already answered, so it makes no calls. In `results/`, conditions C0–C5 follow the case-study table in Section 5.5.

## License

The scripts (`*.py`) are released under the MIT License (`LICENSE`). The data, documentation and supplementary material are released under the Creative Commons Attribution 4.0 International License (`LICENSE-DATA`). Requirement, issue and class text and identifiers taken from the benchmarks, which appear in `llm-case/inputs/`, `llm-case/raw/` and `benchmarks/jedit/gold.json`, remain subject to the terms of their sources.
