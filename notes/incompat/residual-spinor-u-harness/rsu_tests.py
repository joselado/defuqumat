"""Run one batch of tests whose arguments are in a file (``tests-<name>.txt``).

The arguments live in a file, one file per process. On 2026-11-27 three runs of
eight test files in one process ended with a bare ``Terminated`` at the same
test. Most likely that is the 4 GB cap of py1.sh rather than a kill from
outside: the user manager's ``DefaultOOMPolicy=stop`` stops the whole scope
with SIGTERM after the kernel's OOM kill, so neither ``Killed`` nor exit 137
is printed. Inferred (the same kill point three times, and the policy read with
``systemctl --user show``); the journal is not readable for this account.
"""

import shlex
import sys

import pytest

with open(sys.argv[1]) as handle:
    arguments = shlex.split(handle.read())
sys.exit(pytest.main(arguments))
