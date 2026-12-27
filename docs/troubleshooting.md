# Troubleshooting

Use this guide when setup, training, inference, benchmark or demo runs do not behave as expected.

## Start with the basics

- Confirm your Python version and install dependencies from `requirements.txt` or the lock file named in the README.
- Copy `.env.example` to your local environment file and fill in only the values you need. Never commit secrets.
- Run commands from the repository root unless the README for a subfolder says otherwise.
- Note the exact command, commit, operating system and first error message.

## Dependency install fails

Create a clean virtual environment, upgrade the installer tools in that environment, and install again. If a package needs a system library or a specific CUDA version, include that version in your report instead of forcing a different package build.

## Training does not start

Check that data paths in your configuration point to files that exist, that output folders are writable, and that the selected device is available. Try the smallest demo or smoke run in `demo` or `scripts` before a full training run.

## Training runs out of memory

Reduce batch size, sequence length or model size, and close other GPU jobs. Note your GPU model, memory size, batch size and the point where memory failed, because the fix differs for data loading and model execution.

## Inference output looks wrong

Confirm you loaded the checkpoint that matches the configuration, preprocessing and label mapping used in training. Run one known example from `demo` or `benchmark` and compare the input shape and output fields before changing model code.

## Benchmark numbers differ between runs

Record hardware, driver, Python package versions, seed, dataset split and whether other jobs were running. Use the scripts in `benchmark` and `metrics` so results stay comparable.

## Still stuck

Search existing issues, then open one with steps to reproduce, expected behaviour, actual behaviour, environment details and logs with secrets removed.
