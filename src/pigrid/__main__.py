"""Allow ``python -m pigrid`` as an alias of the ``pigrid`` command."""

from pigrid.cli import main

raise SystemExit(main())
