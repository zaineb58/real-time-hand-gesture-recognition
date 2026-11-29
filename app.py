"""Entry point for collecting data or running the webcam application."""

import argparse
import sys

from gesture_recognition.data_collection import build_parser as collection_parser
from gesture_recognition.data_collection import collect
from gesture_recognition.realtime import build_parser as realtime_parser
from gesture_recognition.realtime import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "realtime"))
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        parser.parse_args(sys.argv[1:2])
        return
    args = parser.parse_args(sys.argv[1:2])
    mode_parser = collection_parser() if args.mode == "collect" else realtime_parser()
    mode_args = mode_parser.parse_args(sys.argv[2:])
    (collect if args.mode == "collect" else run)(mode_args)


if __name__ == "__main__":
    main()
