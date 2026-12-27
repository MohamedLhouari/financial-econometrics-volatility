"""Enable ``python -m fin_econometrics`` execution."""

import sys

from fin_econometrics.cli import main

if __name__ == "__main__":
    sys.exit(main())
