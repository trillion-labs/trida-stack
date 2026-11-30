#!/bin/bash
# tau2-bench (airline, retail, telecom) alone, at the agentic suite's tracked setting: serves the model exactly as run_suite.sh does (same replicas,
# sampling, simulator and judge options), runs only this benchmark, then scores it. All run_suite.sh env knobs
# apply (MODEL, MODE, GPUS, OUT, SIM_GPUS, ...); see run_suite.sh and README.md.
#
#   MODEL=/path/to/ckpt bash benchmark/agentic/run_tau2.sh
exec env BENCHES=tau2 bash "$(dirname "${BASH_SOURCE[0]}")/run_suite.sh" "$@"
