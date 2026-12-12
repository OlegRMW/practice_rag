import argparse
import sys
from contextlib import closing
from dataclasses import asdict
from functools import partial
from pathlib import Path

from rag_practice import providers
from rag_practice.config import (
    CANDIDATE_LIMIT, DATA_DIR, EMBEDDING_MODEL, GENERATION_MODEL, INDEX_ALIAS, JUDGE_MODELS,
    MLFLOW_EXPERIMENT, RagError, load_settings,
)
from rag_practice.documents import fingerprint
from rag_practice.evaluation import evaluate, load_examples, write_report
from rag_practice.graph import NO_ANSWER, build_graph
from rag_practice.index import publish_corpus, read_snapshot
from rag_practice.retrieval import RRF_CONSTANT, HybridRetriever
from rag_practice.tracking import log_evaluation


def run_index(args: argparse.Namespace) -> int:
    settings = load_settings("index")
    with closing(providers.make_qdrant(settings)) as client:
        snapshot, total = publish_corpus(client, providers.make_embedder(settings), args.articles)
    print(f"Проиндексировано чанков: {total}.")
    print(f"Коллекция: {snapshot.collection}. Псевдоним: {INDEX_ALIAS}.")
    return 0


def make_answer_graph(client, settings):
    snapshot = read_snapshot(client)
    retriever = HybridRetriever(client, providers.make_embedder(settings), snapshot)
    retrieve = partial(retriever.retrieve, top_k=settings.top_k)
    return build_graph(retrieve, providers.make_chat(settings, GENERATION_MODEL)), snapshot


def run_ask(args: argparse.Namespace) -> int:
    question = args.question.strip()
    if not question:
        raise RagError("Передайте непустой вопрос.")
    settings = load_settings("ask", args.top_k)
    with closing(providers.make_qdrant(settings)) as client:
        graph, _ = make_answer_graph(client, settings)
        result = graph.invoke({"question": question})["result"]
    print(result.text)
    if result.text != NO_ANSWER and result.sources:
        print("\nИсточники контекста")
        articles = {hit.chunk.article_id: hit.chunk.title for hit in result.sources}
        for article_id, title in articles.items():
            print(f"- {article_id} — {title}")
    return 0


def run_evaluate(args: argparse.Namespace) -> int:
    examples = load_examples(args.questions, args.ground_truth)
    settings = load_settings("evaluate", args.top_k)
    with closing(providers.make_qdrant(settings)) as client:
        graph, snapshot = make_answer_graph(client, settings)
        judges = {name: providers.make_chat(settings, name) for name in JUDGE_MODELS}
        params = {
            "collection": snapshot.collection,
            "index_revision": snapshot.revision,
            "dataset_revision": fingerprint([asdict(example) for example in examples]),
            "dataset_size": len(examples),
            "embedding_model": EMBEDDING_MODEL,
            "generation_model": GENERATION_MODEL,
            "judge_models": ", ".join(JUDGE_MODELS),
            "top_k": settings.top_k,
            "candidate_limit": CANDIDATE_LIMIT,
            "rrf_constant": RRF_CONSTANT,
        }

        def progress(step: int, total: int) -> None:
            if step == 1 or step % 5 == 0 or step == total:
                print(f"Обработано вопросов: {step}/{total}.", file=sys.stderr, flush=True)

        report = evaluate(
            examples, lambda question: graph.invoke({"question": question})["result"],
            judges, params, progress,
        )
    if args.output is not None:
        write_report(args.output, report)
        print(f"JSON: {args.output}")
    print(f"Успешно: {report['successful']}/{report['total']}. Ошибок: {report['failed']}.")
    if report["failed"]:
        for row in report["results"]:
            if "error" in row:
                print(f"{row['id']}: {row['error']}", file=sys.stderr)
        return 1

    for metric, value in report["metrics"].items():
        print(f"{metric}: {value:.4f}")
    run_id = log_evaluation(report, settings.tracking_uri)
    print(f"MLflow: {MLFLOW_EXPERIMENT}, run {run_id}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Гибридный поиск и ответы по корпусу")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Проиндексировать корпус")
    index.add_argument("--articles", type=Path, default=DATA_DIR / "articles.json")
    index.set_defaults(handler=run_index)

    ask = commands.add_parser("ask", help="Ответить на один вопрос")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int)
    ask.set_defaults(handler=run_ask)

    evaluate = commands.add_parser("evaluate", help="Оценить ответы на всём наборе")
    evaluate.add_argument("--questions", type=Path, default=DATA_DIR / "questions.json")
    evaluate.add_argument("--ground-truth", type=Path, default=DATA_DIR / "ground_truth.json")
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--top-k", type=int)
    evaluate.set_defaults(handler=run_evaluate)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except RagError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
