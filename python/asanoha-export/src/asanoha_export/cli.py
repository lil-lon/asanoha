"""Command-line entry point."""

import argparse
from pathlib import Path

from asanoha_export import bench, layer, model, nblist, ops, pretrained, sph, tp


def main():
    parser = argparse.ArgumentParser(prog="asanoha-export")
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("fixtures", help="write the test fixtures")
    fixtures.add_argument("out", type=Path, help="the repository's fixtures directory")
    export = commands.add_parser("export", help="write the model file of a nequix model")
    export.add_argument("nqx", type=Path, help="the nequix model (.nqx)")
    export.add_argument("out", type=Path, help="the model file to write")
    fixtures_pretrained = commands.add_parser(
        "fixtures-pretrained", help="write the test fixtures of a pretrained nequix model"
    )
    fixtures_pretrained.add_argument("nqx", type=Path, help="the nequix model (.nqx)")
    fixtures_pretrained.add_argument("out", type=Path, help="the repository's fixtures directory")
    commands.add_parser("bench-nblist", help="time the matscipy and vesin neighbor lists")
    args = parser.parse_args()
    if args.command == "fixtures":
        nblist.write(args.out / "nblist")
        sph.write(args.out / "sph")
        tp.write(args.out / "tp")
        ops.write(args.out / "ops")
        layer.write(args.out / "nequix")
        model.write(args.out / "nequix")
    elif args.command == "export":
        pretrained.export(args.nqx, args.out)
    elif args.command == "fixtures-pretrained":
        pretrained.write(args.nqx, args.out / "nequix")
    else:
        bench.run()
