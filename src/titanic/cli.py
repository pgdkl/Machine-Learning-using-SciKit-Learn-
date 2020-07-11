"""Command-line interface for the Titanic survival project."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .data import (
    dataset_overview,
    load_data,
    make_train_test_split,
    split_features_target,
)
from .evaluate import (
    compare_models,
    format_comparison_table,
    format_metrics,
    save_comparison,
)
from .models import get_model_label
from .predict import (
    DEFAULT_MODEL_PATH,
    save_model,
    train_and_evaluate,
    train_final_model,
)


def build_parser():
    """Create the top-level argument parser and register subcommands."""
    parser = argparse.ArgumentParser(
        prog="titanic",
        description="Titanic survival prediction command-line tools.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"titanic-ml {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    overview_parser = subparsers.add_parser(
        "overview",
        help="Show dataset summary statistics",
    )
    overview_parser.set_defaults(func=command_overview)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Train, evaluate and cross-validate one model",
    )
    evaluate_parser.add_argument(
        "--model",
        default="logistic_regression",
        help="Registered model name (default: logistic_regression)",
    )
    evaluate_parser.add_argument("--test-size", type=float, default=0.2)
    evaluate_parser.add_argument("--random-state", type=int, default=42)
    evaluate_parser.add_argument("--cv", type=int, default=5)
    evaluate_parser.set_defaults(func=command_evaluate)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare all registered models on a train/test split",
    )
    compare_parser.add_argument("--cv", type=int, default=5)
    compare_parser.add_argument("--random-state", type=int, default=42)
    compare_parser.add_argument(
        "--output",
        default=None,
        help="Write the JSON comparison to this path",
    )
    compare_parser.add_argument(
        "--markdown",
        default=None,
        help="Write a Markdown comparison table to this path",
    )
    compare_parser.set_defaults(func=command_compare)

    train_parser = subparsers.add_parser(
        "train",
        help="Train and save the final model on all rows",
    )
    train_parser.add_argument("--model", default="random_forest")
    train_parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    train_parser.add_argument("--random-state", type=int, default=42)
    train_parser.set_defaults(func=command_train)
    return parser


def command_overview(args):
    """Print a summary of the bundled Titanic dataset."""
    overview = dataset_overview()
    print("Titanic dataset overview")
    print(f"Rows: {overview['rows']}")
    print(f"Survived: {overview['survived']}")
    print(f"Died: {overview['died']}")
    print(f"Survival rate: {overview['survival_rate'] * 100:.2f}%")
    print("Missing values:")
    for column, count in overview["missing_counts"].items():
        percent = overview["missing_percent"][column]
        print(f"  {column}: {count} ({percent:.2f}%)")
    print("Class counts:")
    for pclass, count in overview["class_counts"].items():
        print(f"  {pclass}: {count}")
    print("Sex counts:")
    for sex, count in overview["sex_counts"].items():
        print(f"  {sex}: {count}")
    print("Embarked counts:")
    for port, count in overview["embarked_counts"].items():
        print(f"  {port}: {count}")
    return 0


def command_evaluate(args):
    """Evaluate a single model on a stratified train/test split."""
    result = train_and_evaluate(
        model_name=args.model,
        test_size=args.test_size,
        random_state=args.random_state,
        cv=args.cv,
    )
    print(format_metrics(result["metrics"], title=result["label"]))
    cv = result["cv"]
    if cv["mean"] is None:
        print("Cross-validation: skipped")
    else:
        print(
            f"Cross-validation accuracy: {cv['mean']:.4f} "
            f"+/- {cv['std']:.4f} ({len(cv['scores'])} folds)"
        )
    return 0


def command_compare(args):
    """Compare all registered models on a train/test split."""
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        random_state=args.random_state,
    )
    rows = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        cv=args.cv,
        random_state=args.random_state,
    )
    print(format_comparison_table(rows))
    if args.output or args.markdown:
        if args.output:
            json_path = Path(args.output)
        else:
            json_path = Path(args.markdown).with_suffix(".json")
        save_comparison(rows, json_path, args.markdown)
        print(f"Saved comparison: {json_path}")
        if args.markdown:
            print(f"Saved markdown: {args.markdown}")
    return 0


def command_train(args):
    """Train the final model on all rows and persist it."""
    result = train_final_model(
        model_name=args.model,
        random_state=args.random_state,
    )
    save_model(result["pipeline"], args.output)
    print(f"Model: {get_model_label(result['model_name'])}")
    print(f"Training rows: {result['training_rows']}")
    print(f"Saved model to: {args.output}")
    return 0


def main(argv=None):
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
