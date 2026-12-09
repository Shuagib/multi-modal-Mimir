#!/usr/bin/env bash
cd "$(dirname "$0")/.."
PROJECTOR=shuffle OUT_TOKENS=128 RUN_GROUP=128-tokens_shuffle ./pipeline/run_all.sh
PROJECTOR=shuffle OUT_TOKENS=64  RUN_GROUP=64-tokens_shuffle  ./pipeline/run_all.sh
PROJECTOR=shuffle OUT_TOKENS=16  RUN_GROUP=16-tokens_shuffle  ./pipeline/run_all.sh