import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from maipp.config.loader import get_args
from maipp.runners.test_runner import TestRunner

def main():
    args = get_args()
    runner = TestRunner(args)
    runner.run()

if __name__ == "__main__":
    main()
