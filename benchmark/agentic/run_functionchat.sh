#!/bin/bash
# FunctionChat-Bench (dialog, singlecall, call decision) alone, at the agentic suite's tracked setting: serves the model exactly as run_suite.sh does (same replicas,
# sampling, simulator and judge options), runs only this benchmark, then scores it. All run_suite.sh env knobs
# apply (MODEL, MODE, GPUS, OUT, SIM_GPUS, ...); see run_suite.sh and README.md.
#
#   MODEL=/path/to/ckpt bash benchmark/agentic/run_functionchat.sh
exec env BENCHES=fc bash "$(dirname "${BASH_SOURCE[0]}")/run_suite.sh" "$@"
