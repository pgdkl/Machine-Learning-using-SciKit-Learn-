"""Command-line interface for the Titanic survival project."""

import argparse
import sys

from . import __version__
from .data import dataset_overview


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


def main(argv=None):
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
