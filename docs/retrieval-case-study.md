# When does SparkDocs find the right passage?

SparkDocs once missed the seven-day deadline for outdoor battery claims. The question said “power-cell,” and keyword search missed the policy on page 3. Dense retrieval found it. That failure started a series of tests that led me to use dense search with BGE-small and six excerpts in both Streamlit and MCP.

## What I measured

The results below are from single-turn queries. The chat interface was added later.

The study uses six fictional documents, two each in PDF, DOCX, and PPTX. Each document has five labeled questions covering an exact identifier, a paraphrase, similar sections with different rules, a question that needs two passages, and a missing answer. The development and holdout splits use different documents. Treat the current holdout as evaluated. If I tune the pipeline using its misses, I will bring fresh documents for the next holdout.

The runner compares BM25, dense retrieval, hybrid retrieval, and hybrid retrieval with the production reranker. The default run measures BM25 using SparkDocs ingestion, chunking, and keyword scoring. The optional model run uses SparkDocs' FastEmbed models. Each configuration uses the same candidate, final passage, and character budgets. I count how often every required passage reaches the final six and report the rank of the first supporting passage and query time after model construction and document indexing. These short fixtures exercise evidence selection, with limited coverage of long documents and candidate cutoffs.

## The baseline miss

BM25 returned every labeled passage for 12 of 12 answerable development questions and 11 of 12 answerable holdout questions. Each split also contains three unanswerable questions. These counts measure evidence retrieval.

The holdout miss asked how much time someone has to submit a power-cell claim for a unit used outdoors. Page 3 of the Maple claims handbook says outdoor battery claims must be filed within seven calendar days of discovery. Page 2 gives indoor devices 30 days. BM25 returned pages 5 and 6, which discuss claims but contain no deadline for outdoor devices. The supporting page never entered the candidate list. The query says *power-cell* and *outdoors*, while the source says *battery* and *outdoor*. The keyword ranker matches literal tokens and does not stem them.

## What GPT-6 Luna did with the evidence

I ran GPT-6 Luna on the 15 holdout questions using BM25 evidence, plus one replay with the labeled evidence. Eleven of 12 answerable questions passed the literal answer and labeled-citation checks. All three unanswerable questions matched an abstention phrase. Citation labels identify the excerpts Luna saw. For an abstention, a citation does not establish that the full document lacks the answer.

On the Maple question, Luna abstained when it saw pages 5 and 6. With page 3 supplied directly, it answered seven calendar days from discovery and cited page 3. The replay shows that supplying the missing passage recovered the answer in this run.

## What dense search and reranking changed

| Retrieval mode | All required passages in final six | MRR@6 | Median query time | Maple page 3 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 11/12 | 0.875 | 0.185 ms | Absent |
| Dense | 12/12 | 1.000 | 6.527 ms | 1st |
| Hybrid | 12/12 | 0.944 | 6.739 ms | 3rd |
| Hybrid with reranking | 12/12 | 0.958 | 53.975 ms | 1st |

Dense search recovered page 3. Fusion moved it behind two keyword matches, and reranking moved it back to first. Across the holdout, reranking improved the fused ranking without adding evidence coverage. Dense-only ranked the first expected passage first for every answerable question and had the lowest median query time of the model-assisted modes. These results make dense-only worth comparing on fresh documents before changing the production default.

## How hybrid retrieval recovered the missed deadline

With hybrid retrieval and reranking feeding the same GPT-6 Luna model, I counted 12 supported answers out of 12 answerable holdout questions and three abstentions out of three unanswerable questions. All 15 responses passed service validation. The automated abstention check counted two. The third response said the document did not specify a minimum device weight for pickup, which I counted as an abstention after reading it.

The retrieved excerpts included both the seven-day outdoor policy and the 30-day indoor policy. Luna gave the seven-day deadline and cited page 3. That recovered the original miss without supplying the labeled passage by hand.

I initially kept hybrid retrieval with reranking. Dense-only earned a follow-up on fresh documents because it covered the same evidence, ranked the first supporting passage higher, and queried faster on this holdout. This run measures live answer quality for BM25 and the production pipeline. It leaves dense-only answer quality and behavior on longer documents open.

## Follow-up questions in chat

Ask SparkDocs starts each document question with a fresh evidence search. It can use up to two recent user
questions, capped at 600 characters in total, as context for retrieval and answer generation.
The answer shows its own expandable sources. Citation validation checks those sources against
the evidence selected for that turn. When evidence cannot answer part of a question, the chat
identifies the gap and can show labeled general guidance. Find Local Evidence shares the loaded
document and lets users inspect retrieved passages without a provider request. The benchmark
measures the grounded pipeline independently of general chat and its guidance.

In a local retrieval check with the built-in Maple sample, the outdoor battery claim question ranked
page 3 first. The follow-up *What about indoor ones?* ranked page 2 first both with and without the
earlier question as context. The passages specify seven days outdoors and 30 days indoors. This
check confirms the expected evidence was retrieved on both turns. It does not establish a ranking
improvement from context or measure live multi-turn answer quality.

## Expanded retrieval evaluation

The expanded synthetic suite has 72 questions across 12 PDF, DOCX, and PPTX documents. It adds
42 questions from six new documents to the original split. The 57-question holdout contains 42
answerable questions and 15 unanswerable questions with related text. The development set has 12
answerable questions and three unanswerable questions.

A retrieval pass means every labeled supporting passage appeared in the final six excerpts. MRR@6
scores the position of the first supporting passage. Empty retrieval on unanswerable questions is
reported separately. The local evaluation made zero provider calls.

| Retrieval mode | Holdout evidence pass rate | MRR@6 | Median query time | Empty retrieval on unanswerable questions |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 34/42 (81.0%) | 0.782 | 0.153 ms | 1/15 |
| Dense only | 42/42 (100%) | 1.000 | 6.719 ms | 0/15 |
| Hybrid without reranking | 42/42 (100%) | 0.944 | 6.845 ms | 0/15 |
| Hybrid with reranking | 42/42 (100%) | 0.976 | 39.712 ms | 0/15 |

All four modes passed all 12 answerable development questions. On the holdout, dense-only covered
the same evidence as production retrieval and ranked the first supporting passage higher on
average. Reranking improved the fused ranking without improving evidence coverage. These short
synthetic documents give most questions a small candidate pool, so the result does not establish
the same coverage on longer real-world documents. The unanswerable cases measure whether retrieval
returned anything. A separate live run measured abstention under the production retrieval path.

### Live abstention on the new cases

GPT-6 Luna received excerpts from hybrid retrieval with reranking for all 12 newly added
unanswerable holdout questions. All **12/12** replies explicitly said the supplied information
was insufficient. I reviewed the replies against the synthetic sources and found no invented
answer to the missing question. The runner also detected all 12 abstentions, with zero provider
errors or rejected responses. Where the model cited a related passage, that citation identifies
context it saw and does not establish absence across a document. The result applies to this model,
retrieval configuration, and 12-question cohort.

## Choosing the application retriever

Streamlit and MCP now use dense retrieval. The decision benchmark reproduces the comparison
against the previous hybrid retriever with reranking:

```powershell
uv run --locked python -m benchmarks.sparkdocs.decision
```

The runner replays the published 57-question holdout and adds 27 questions across three
60-section synthetic documents. Each new document tests a different failure mode:
paraphrased equipment names at different depots, similar authorization IDs, or two
required passages from the same dispatch site. It checks every source label after parsing
and checks that both the dense production retriever and the historical baseline reproduce
their benchmark excerpts on every query.

All five configurations use the same six-excerpt budget. The retrieval pick must retain
every answerable case the previous pipeline passed. Among eligible candidates, the runner
maximizes complete evidence coverage and breaks ties in favor of simpler configurations.
The report includes per-question regressions, first-support MRR, retrieval timings and
unanswerable cases. Returning a related passage for an unanswerable question is common.
Answer abstention requires a separate generation check.

To include a paired GPT-6 Luna check, append `--env-file $envFile` to the command. It
compares the pick and the previous retriever (dense and current if the baseline wins) on the
same nine predetermined stress questions, with at most 18 provider invocations. The
report includes the generated answers for review. Phrase checks can miss valid wording
or accept incorrect relationships. Check the answers and citations when interpreting the live checks. The default report is `benchmark-results/retrieval-decision.json`.

The 84-question synthetic run supported switching to dense-only.

| Configuration | Complete evidence | MRR@6 | Median retrieval |
| --- | ---: | ---: | ---: |
| BM25 | 56/66 | 0.782 | 0.26 ms |
| Dense | 66/66 | 0.912 | 10.75 ms |
| Hybrid | 66/66 | 0.919 | 11.20 ms |
| Dense with reranking | 65/66 | 0.938 | 75.89 ms |
| Hybrid with reranking | 65/66 | 0.938 | 82.72 ms |

Dense search recovered the Birch radio policy on PDF page 33, which both reranked
configurations dropped from their six excerpts. GPT-6 Luna cited the 45-hour window but
hedged on whether it applied to walkie-talkies, despite passing the automatic check.
Conversely, the baseline correctly abstained on the missing processing fee and got
flagged because its wording fell outside the scorer's expected phrases. These checks
measure one synthetic corpus and a nine-question paired generation sample.

## Choosing the embedding model and excerpt limit

SparkDocs kept **BGE-small-en-v1.5 with six excerpts** after comparing it with BGE-base-en-v1.5 and Snowflake Arctic Embed S and M. The 30-paper QASPER validation screen measured complete annotated evidence in the first six excerpts across 86 aligned questions. The Arctic rerun applied the model's retrieval instruction once to each query and used the same document chunks.

| Model | Complete evidence at six | Median indexing per paper |
| --- | ---: | ---: |
| BGE-small | 40/86 | 4.64 s |
| BGE-base | 41/86 | 14.14 s |
| Arctic S, prefixed | 41/86 | 4.99 s |
| Arctic M, prefixed | 40/86 | 15.84 s |

BGE-base initially led the challengers by one question. Its roughly threefold indexing cost made that gain hard to justify. Arctic M initially scored 16/86 without the query prefix. The corrected run recovered 24 cases in aggregate, tying BGE-small at a substantially higher indexing cost. BGE-small was the fastest to index, and prefixed Arctic S matched BGE-base's coverage at a similar indexing time to BGE-small. Those two advanced to the held-out comparison.

| Evaluation | BGE-small | Arctic S, prefixed |
| --- | ---: | ---: |
| QASPER test split, complete evidence at six | 679/1,232 | **724/1,232** |
| QASPER test split, complete evidence at ten | 828/1,232 | **854/1,232** |
| SparkDocs synthetic suite, complete evidence at six | **66/66** | 63/66 |
| Two real PDFs, labeled evidence at six | 5/6 | 5/6 |

The original QASPER run covered 416 papers and scored 1,232 questions with alignable text evidence. Restoring section headings aligned 15 previously excluded questions, and the full chunk set covered all 15. A separate replay of those 15 found complete evidence for neither model at six. At ten, Arctic S recovered one and BGE-small recovered none. The table uses the original full-run denominator.

On the SparkDocs suite, Arctic S missed two exact authorization IDs and a paraphrased digitizer deadline that BGE-small retrieved. In a targeted GPT-6 Luna check, BGE-small produced supported answers for three of four answerable cases, including both IDs. Arctic S answered one of four and abstained on both IDs after missing their passages. Both correctly abstained on the one unanswerable case. BGE-small retrieved the labeled 72-hour scanner passage, but Luna still abstained on the digitizer question. The retrieval check passed; the answer check did not.

Ten excerpts improved evidence coverage on QASPER. In a separate nine-question validation pilot with BGE-small and GPT-6 Luna, going from six to ten excerpts made the average prompt 60% longer without a consistent answer-quality gain. I kept six. I kept BGE-small because it retrieved all the evidence required by the product suite, including both exact IDs Arctic S missed. Arctic S remains the stronger retriever on the measured QASPER split.

### Local run summary

The QASPER and paired embedder comparisons were run locally. The commands under **Reproduce** cover the earlier experiments; the newer runners and raw reports are not included in this repository. Here are the aggregate checks behind the newer results:

| Check | What the local reports recorded |
| --- | --- |
| QASPER test scope | 416 papers, 1,451 questions: 1,232 scored, 204 without usable text-evidence annotations, 15 whose reference text did not align in the original run |
| Paired results at six | Arctic S alone found complete evidence on 130 questions; BGE-small alone found it on 85 |
| Median indexing per paper / query time | BGE-small: 5.30 s / 10.3 ms; prefixed Arctic S: 4.34 s / 11.4 ms |
| Shared retrieval misses at six | For all 423, at least one complete evidence set was present across the indexed chunks, but neither model surfaced it within six excerpts |
| Live SparkDocs check | Same GPT-6 Luna answer model, up to six excerpts per question, and five selected questions per embedder; a targeted regression check, not a general accuracy estimate |

## Reproduce

Run from the SparkDocs repository root.

```powershell
uv run --locked python -m benchmarks.sparkdocs.run --report benchmark-results/bm25.json
uv run --locked python -m benchmarks.sparkdocs.run --local-models --report benchmark-results/retrieval.json
uv run --locked python -m benchmarks.sparkdocs.run --expanded --local-models --report benchmark-results/expanded-retrieval.json
```

For live GPT-6 Luna generation, supply `OPENAI_API_KEY` in the process environment or pass `--env-file` with a local dotenv path. These commands send only the bundled fictional test inputs. The invocation limit excludes SDK retries.

```powershell
uv run --locked python -m benchmarks.sparkdocs.run --live --split holdout --oracle --review-answers --max-calls 16 --report benchmark-results/luna-holdout.json
uv run --locked python -m benchmarks.sparkdocs.run --local-models --live --split holdout --review-answers --max-calls 15 --report benchmark-results/luna-hybrid-holdout.json
```

The optional gold-evidence replay sends labeled passages directly for selected misses. The answer review file is replaced on each live run that enables it. Review each answer against the evidence for its question before treating citation or phrase matches as quality scores. Git ignores the answer review file and raw reports.

To rerun the 12 new unanswerable cases, use the command below. This cohort saves accepted answers in
`benchmark-results/expanded-abstention-review.json` when answer review is enabled.

```powershell
uv run --locked python -m benchmarks.sparkdocs.run --expanded --new-unanswerable --local-models --live --review-answers --max-calls 12 --report benchmark-results/expanded-abstention.json
```

The [sanitized evidence summary](retrieval-case-study-evidence.json) records the aggregate scores, the Maple trace, and hashes of the reviewed source files. The original runs did not record a Git commit. To pin a future run, supply the full commit with `--source-commit`.
