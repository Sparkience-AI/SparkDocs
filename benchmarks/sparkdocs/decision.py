"""Compare local retrievers on the published holdout and larger, confusable documents."""

import argparse
import json
import random
from pathlib import Path

from benchmarks.sparkdocs.fixtures import EXPANDED_CORPUS, Evidence, Fixture, Question
from benchmarks.sparkdocs.run import (
    MEDIA_TYPES,
    MODEL,
    evaluate_answer,
    rank_of,
    rank_passages,
    retrieval_trace,
    summarize,
)
from scripts.openai_probe import read_key
from sparkdocs.ingestion import ingest_upload
from sparkdocs.providers import OpenAIProvider
from sparkdocs.retrieval import (
    DenseRetriever,
    FastEmbedDense,
    FastEmbedReranker,
    HybridRetriever,
    build_index,
)

# For equal evidence coverage prefer fewer stages, then fewer learned models.
MODES = ("bm25", "dense", "hybrid", "dense_rerank", "hybrid_rerank")
BASELINE = "hybrid_rerank"
SITES = ("Maple", "Cedar", "Alder", "Birch", "Elm", "Aspen")
ITEMS = {
    "camera": "photography gear",
    "radio": "walkie-talkie",
    "lamp": "light",
    "tablet": "touchscreen device",
    "printer": "printing unit",
    "scanner": "digitizer",
    "drill": "hole boring tool",
    "projector": "presentation beamer",
    "fan": "air circulator",
    "fridge": "refrigerator",
}
FORMATS = {
    "manual": ("pdf", "PDF page"),
    "catalog": ("docx", "DOCX paragraph"),
    "dispatch": ("pptx", "PPTX slide"),
}


def stress_fixture(name):
    fmt, prefix = FORMATS[name]
    records = [(site, item) for site in SITES for item in ITEMS]
    random.Random(591).shuffle(records)
    passages = []
    questions = []
    for i, (site, item) in enumerate(records):
        code = f"RC-{761 + i // 6}{'ABCDEF'[i % 6]}"
        deadline = f"{13 + i} hours"
        desk = f"desk {81 - i}"
        if name == "manual":
            passage = f"{site} depot. A faulty {item} must be returned within {deadline}."
        elif name == "catalog":
            passage = f"Return authorization {code}. Route the package to {desk} at {site}."
        else:
            passage = f"{site} dispatch. If a {item} is lost, contact {desk} within {deadline}."
        passages.append(passage)
    for j, i in enumerate((0, 7, 16, 23, 32, 41, 50, 59)):
        site, item = records[i]
        code = f"RC-{761 + i // 6}{'ABCDEF'[i % 6]}"
        deadline = f"{13 + i} hours"
        desk = f"desk {81 - i}"
        labels = [(i, deadline)]
        if name == "manual":
            synonym = ITEMS[item]
            query = f"At {site}, how long can I keep a broken {synonym} before handing it back?"
            category = "paraphrase_and_site"
        elif name == "catalog":
            query = f"Where should I send the package with authorization {code}?"
            category = "near_identical_ids"
            labels = [(i, desk)]
        else:
            other = next(k for k, (s, it) in enumerate(records) if s == site and it != item)
            query = (
                f"At {site}, which desks handle a missing {item} and a missing "
                f"{records[other][1]}, respectively?"
            )
            category = "two_similar_sections"
            labels = [(i, desk), (other, f"desk {81 - other}")]
        markers = tuple(span for _, span in labels)
        questions.append(
            Question(
                f"{name}-{j}",
                query,
                ", ".join(markers),
                tuple(Evidence(f"{prefix} {k + 1}", span) for k, span in labels),
                category,
                markers,
            )
        )
    questions.append(
        Question(
            f"{name}-missing", "What late processing fee must I pay?", None, (), "unanswerable", ()
        )
    )
    return Fixture(name, "holdout", fmt, tuple(passages), tuple(questions))


def report_scores(rows):
    summary = summarize(rows, MODES)["retrieval"]
    passed = {
        mode: {r["id"] for r in rows if r["retrieval"][mode]["all_required_in_evidence"]}
        for mode in MODES
    }
    eligible = []
    for mode in MODES:
        losses = sorted(passed[BASELINE] - passed[mode])
        summary[mode]["lost_vs_current"] = losses
        summary[mode]["gained_vs_current"] = sorted(passed[mode] - passed[BASELINE])
        if not losses:
            eligible.append(mode)
    # Never trade away a known answer from the current pipeline just to boost the total.
    return summary, max(eligible, key=lambda mode: len(passed[mode]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("benchmark-results/retrieval-decision.json")
    )
    parser.add_argument(
        "--env-file", type=Path, help="Opt into a paired OpenAI answer check (at most 18 calls)."
    )
    args = parser.parse_args()
    provider = None
    if args.env_file:
        key = read_key(args.env_file)
        if not key:
            parser.error("OPENAI_API_KEY missing from the supplied file")
        provider = OpenAIProvider(key, model=MODEL)

    dense, reranker = FastEmbedDense(), FastEmbedReranker()
    baseline = HybridRetriever(dense, reranker)
    production = DenseRetriever(dense)
    fixtures = [f for f in EXPANDED_CORPUS if f.split == "holdout"]
    rows, samples = [], []
    for fixture in [*fixtures, *(stress_fixture(name) for name in FORMATS)]:
        document = ingest_upload(
            filename=fixture.filename,
            claimed_media_type=MEDIA_TYPES[fixture.format],
            content=fixture.render(),
        )
        index = build_index(document, dense)
        stress = fixture.id in FORMATS
        if stress and len(index.chunks) <= 20:
            raise ValueError("Stress document must exceed the production shortlist.")
        print(f"{fixture.filename}: {len(index.chunks)} chunks", flush=True)
        for q in fixture.questions:
            if any(rank_of(index.chunks, label) is None for label in q.evidence):
                raise ValueError(f"Missing source label for {q.id}")
            rankings = rank_passages(index, q.text, dense, reranker, compare_dense_rerank=True)
            if rankings[BASELINE].evidence != baseline.retrieve(index, q.text):
                raise ValueError(f"Baseline parity failed for {q.id}")
            if rankings["dense"].evidence != production.retrieve(index, q.text):
                raise ValueError(f"Dense production parity failed for {q.id}")
            rows.append(
                {
                    "id": q.id,
                    "category": q.category,
                    "document": fixture.filename,
                    "cohort": "stress" if stress else "published",
                    "retrieval": {m: retrieval_trace(rankings[m], q) for m in MODES},
                }
            )
            if (
                provider
                and stress
                and q in (fixture.questions[0], fixture.questions[4], fixture.questions[-1])
            ):
                samples.append((q, index, rankings))
    scores, pick = report_scores(rows)
    report = {
        "retrieval_pick": pick,
        "summary": scores,
        "cohorts": {
            cohort: summarize([r for r in rows if r["cohort"] == cohort], MODES)["retrieval"]
            for cohort in ("published", "stress")
        },
        "cases": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Mode                 All evidence    MRR@6   Median ms   Lost vs current")
    for mode, score in scores.items():
        print(
            f"{mode:<20} {score['all_required_in_evidence_count']:>3}/"
            f"{score['answerable_questions']:<8} {score['mean_reciprocal_rank_at_6']:.3f}"
            f"     {score['median_retrieval_ms']:7.2f}   {len(score['lost_vs_current'])}"
        )
    print(f"Retrieval pick: {pick}. Report: {args.report}")
    if provider:
        checks = []
        review = []
        for q, index, ranks in samples:
            for mode in (BASELINE, pick if pick != BASELINE else "dense"):
                result = evaluate_answer(
                    provider, q, index, ranks[mode].evidence, review_answers=review, stage=mode
                )
                passed = (
                    result.get("all_labeled_passages_cited")
                    and result.get("literal_answer_markers_present")
                    and not result.get("abstention_marker_detected")
                    if q.evidence
                    else result.get("abstention_marker_detected")
                    or result["status"] == "empty_retrieval"
                )
                checks.append({"id": q.id, "mode": mode, "pass": bool(passed), **result})
                print(
                    f"{q.id} {mode}: {'PASS' if passed else 'REVIEW'} ({result['status']})",
                    flush=True,
                )
        report["live"] = {"model": MODEL, "checks": checks, "answers": review}
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return int(any(not c["pass"] for c in checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
