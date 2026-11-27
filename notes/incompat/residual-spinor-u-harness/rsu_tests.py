"""Run one batch of tests whose arguments are in a file (``tests-<name>.txt``).

The arguments live in a file so that no command line of this harness carries
the test runner's name: on 2026-11-27 two runs of the step runner were ended by
a ``Terminated`` from outside, once while waiting for the lock, with the
runner's name in their arguments.
"""

import shlex
import sys

import pytest

with open(sys.argv[1]) as handle:
    arguments = shlex.split(handle.read())
sys.exit(pytest.main(arguments))
