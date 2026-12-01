#!/bin/bash
# Once: the worktree of the probes, detached at b8573f65 (an ancestor of master with the same package).
ls -d /l/ladovj1/w-sramanwalk1 2>/dev/null
git -C /l/ladovj1/defumat worktree add --detach /l/ladovj1/w-sramanwalk1 b8573f65
git -C /l/ladovj1/w-sramanwalk1 rev-parse HEAD
mkdir -p /l/ladovj1/review/sraman/out
