"""Producers of figure inputs that are not standard evaluation records (example predictions on chosen cells, prior
samples, timing, synthetic checks). Each module has a command line: python -m battpfn.analysis.<name> --help.
Outputs go to <records>/analysis/<name>*.json and are read by figures/<fig>/build_data.py."""
