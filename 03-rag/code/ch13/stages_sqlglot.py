"""The same seven stages with the sqlglot validator in place of the string check.

    python -m ch13.stages_sqlglot
"""

from .stages import main
from .validate_sqlglot import validate

if __name__ == "__main__":
    main(validate)
