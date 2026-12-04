# Literature audit: how traceability link recovery papers choose and report operating points

## 1. Purpose

The F1 that a traceability link recovery (TLR) tool reports depends on where its ranked list is cut, and differences between tools at a cut can come from list length rather than ranking quality. The audit counts, over TLR papers in the scope of Section 2, how often an evaluation

- reports only ranking metrics (MAP, MRR, AP and similar), with no list of proposed links;
- reports precision, recall or F1 at a cut, and whether it says how that cut was chosen;
- chooses the cut on the same data it is evaluated on;
- reports how many links were proposed, per query or in total;
- compares methods at the same number of proposals.

The audit describes the literature as it is. Coding does not depend on whether a paper's practice agrees with the study's argument, and an unexpected result is as useful as an expected one.

## 2. Scope

**Time window.** Papers published from 2015 to 2026. 2015 is the year of the benchmarking guidelines by Shin, Hayes and Cleland-Huang (International Symposium on Software and Systems Traceability, SST 2015).

**Venues.**
- Conferences: ICSE, ESEC/FSE (FSE), ASE, RE, REFSQ, ICSME, SANER, ICPC, MSR.
- Journals: IEEE TSE, ACM TOSEM, EMSE, JSS, IST, Automated Software Engineering, Requirements Engineering (Springer).
- Workshops and symposia: the Software and Systems Traceability (SST) symposium and workshop series.
- A paper from another peer-reviewed venue may be included when it is found by snowballing and meets the inclusion criteria. Record the venue as it is.

**Include a paper when all of the following hold.**
1. It proposes or evaluates an automated technique that recovers trace links between two artifact types.
2. At least one side is natural-language text, such as requirements, use cases, issues, user stories or documentation. The other side is source code (files, classes or methods), another natural-language artifact, a model or a test.
3. It reports a quantitative evaluation against a reference set of links.

Include IR-based, embedding-based, supervised learning, graph-based, LLM-based and hybrid techniques.

**Exclude** the following:
- position papers, vision papers and tool demonstrations without a quantitative evaluation;
- surveys and mapping studies (use them for snowballing; see Section 3);
- trace maintenance, trace visualization and trace-link evolution studies that do not recover links;
- issue-to-commit linking (for example, recovering missing links between bug reports and commits). If you find such papers, list them separately with the reason "issue-commit", but do not code them;
- theses, preprints that were later published (code the published version), and duplicate journal extensions (code the journal version; note the conference version).

If one paper reports several studies, code the study that the paper presents as its main evaluation, normally the one behind its headline results table.

## 3. Search procedure

1. **Database search.** Search DBLP, Google Scholar and Scopus or IEEE Xplore and the ACM Digital Library with these strings, alone and combined with the venue names:
   - "traceability link recovery"
   - "trace link recovery"
   - "requirements traceability" AND ("information retrieval" OR "deep learning" OR "language model" OR "LLM")
   - "requirements to code" traceability
   - "issue to code" OR "bug report to code" traceability
   - "software traceability" AND ("BERT" OR "embedding" OR "transformer")
2. **Backward and forward snowballing** from these seed papers:
   - the systematic mapping of IR-based trace recovery by Borg, Runeson and Ardö (EMSE 2014);
   - Hey et al., FTLR (ICSME 2021);
   - Gao et al., TAROT (ASE 2022);
   - Lin et al., T-BERT (ICSE 2021);
   - Guo, Cheng and Cleland-Huang, semantically enhanced traceability with deep learning (ICSE 2017);
   - Wang et al., HGNNLink (Automated Software Engineering, 2025);
   - Fuchß et al., LiSSA (ICSE 2025).

   Check the reference list of each included paper and the papers citing it (Google Scholar "Cited by"). Stop when a round adds no new included paper.
3. **Verification.** Every paper in the final list must have a DOI or a stable publisher URL that you have opened. **Do not list a paper you cannot locate. Do not reconstruct titles, authors, years or DOIs from memory.** If you are unsure whether a paper exists, leave it out and mention it in the notes.
4. **Log the counts at each step:** records found, after duplicates removed, after title/abstract screening and after full-text screening. Give the main exclusion reasons with counts.

## 4. What to extract from each included paper

Read the evaluation section and the main results tables, not only the abstract. Record one row per paper. For each coded field, give the page or section and a short supporting quote of at most two sentences. If the paper does not say, code `not stated`; if it is ambiguous, code `unclear` and explain in the notes. Do not guess.

| Field | Allowed values or format |
|---|---|
| `id` | A1, A2, ... |
| `citation` | Authors, title, venue, year |
| `doi_or_url` | DOI or publisher URL that you opened |
| `artifact_pair` | e.g. requirement→class, issue→file, use case→class, requirement→requirement |
| `granularity` | file / class / method / requirement / other |
| `technique` | IR (VSM, LSI, BM25 and similar) / embeddings / supervised ML or DL / graph / LLM prompting or judging / hybrid |
| `datasets` | Names, e.g. eTour, iTrust, SMOS, eANCI, Albergate, Dronology, LibEST, Derby, Drools |
| `n_projects` | Integer |
| `output_form` | ranked list only / link set only / both |
| `ranking_metrics` | Any of: MAP, MRR, AP, nDCG, Hit@k, R-precision, AUC, none |
| `cut_metrics` | Any of: P/R/F1 at a cut, F2 at a cut, P@k/R@k/F@k, precision–recall curve, none |
| `cut_type` | none / fixed similarity threshold (give value) / query-relative threshold (e.g. fraction of the top score) / constant top-k (give k) / classifier or model decision (e.g. probability ≥ 0.5, LLM yes/no) / per-query or adaptive cut / several thresholds swept / not stated |
| `cut_selection` | a priori or default value / tuned on the evaluation data (e.g. "best F1 threshold" on the test projects) / tuned on separate projects or a held-out split / cross-validation / taken from prior work / not stated / not applicable |
| `reports_n_proposed` | yes / no: does the paper report how many links were proposed, in total or per query? |
| `reports_length_distribution` | yes / no: does it report how the number of proposals varies across queries? |
| `comparison_basis` | How methods are compared at a cut: same threshold value for all / each method at its own best threshold / same k for all / each method at its own decision rule / ranking metrics only / mixed / not applicable |
| `matched_length_comparison` | yes / no: are methods compared at the same number of proposals per query or in total? |
| `threshold_sensitivity` | yes / no: are results shown for more than one cut? |
| `evidence` | Page or section plus a short quote for each coded field |
| `notes` | Anything ambiguous, and the conference version if this is a journal extension |

**Coding rules.**
- P@k, R@k or F@k with one or a few fixed k values counts as `cut_type = constant top-k`.
- A precision–recall curve or a table over several thresholds counts as `several thresholds swept`. If the paper also highlights one threshold in its headline comparison, code that threshold as `cut_type` and set `threshold_sensitivity = yes`.
- "We report F1 at the threshold that maximizes F1", computed on the evaluated projects, is `cut_selection = tuned on the evaluation data`.
- A classifier that outputs links counts as `cut_type = classifier or model decision`. Record whether its decision threshold is stated.
- For LLM judges that answer yes or no per candidate, also record in `notes` how many candidates were shown to the model per query.
- If a paper evaluates baselines with a different cut rule from its own method, code `comparison_basis = mixed` and explain in `notes`.

## 5. Quality control

- Code every paper from its full text. If the full text is not accessible, record the paper as "not accessible" and leave it out of the percentages.
- Keep the evidence quotes. They allow the coding to be checked.

## 6. Outputs

1. `tlr-audit.csv` with one row per included paper and the columns of Section 4.
2. `tlr-audit-excluded.csv` with title, DOI or URL and the exclusion reason for each paper excluded at full-text stage, plus the issue–commit papers.
3. A search log with the counts at each step of Section 3.
4. A summary table with counts and percentages over all included papers and by period (2015–2019, 2020–2023, 2024–2026) and by technique family (IR; embeddings or supervised learning; LLM). Include at least:
   - papers that report only ranking metrics;
   - papers that report P/R/F1 at a cut;
   - among those, papers that state how the cut was chosen;
   - among those, papers that tuned the cut on the evaluation data;
   - papers that report the number of proposed links;
   - papers that report its distribution across queries;
   - papers that compare methods at matched lengths;
   - papers that show more than one cut.

## 7. Things to avoid

- Do not add papers from memory. Every included paper must be verified as described in Section 3.
- Do not infer a field from what papers "usually" do. Code only what the paper states, and use `not stated` otherwise.
- Do not round percentages before reporting the counts. Always give counts with denominators.
- Do not summarize beyond the data.
