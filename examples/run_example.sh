#!/usr/bin/env bash
# Full pipeline on real data. Edit the paths in configs/example.yaml first.
set -euo pipefail
cfg=configs/example.yaml
ssrd-blend align -c "$cfg"                          # ECMWF + ERA5 -> work/aligned.npz
ssrd-blend climatology -c "$cfg" --cutoff 2023
ssrd-blend fit -c "$cfg" --train-years 2015 2016 2017 2018 2019 2020 2021 2022 2023 --clim-cutoff 2023 -o work/model.json
ssrd-blend predict -m work/model.json --ecmwf-dir /path/to/ecmwf_ssrd --init 2024-07-01 -o work/forecast_2024-07-01.nc
