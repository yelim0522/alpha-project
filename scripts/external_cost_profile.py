"""Print frozen model costs/source assumptions. NEVER runs a simulation."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from external_model_profiles import SHAPES, model_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=tuple(SHAPES), default='qwen32b')
    args = parser.parse_args(argv)
    print(json.dumps(model_manifest(args.model), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
