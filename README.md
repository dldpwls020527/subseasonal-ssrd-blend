# ssrd-blend

Daily surface solar irradiance (SSRD) forecasts for lead days 0–27, produced by blending ECMWF
subseasonal forecasts with a climatology using lead-dependent weights. Weights and climatology are
fitted on past years only.

## Installation

```bash
conda env create -f environment.yml      # or: pip install -e .[test]
conda activate ssrd-blend
pytest                                   # unit tests
ssrd-blend demo --out demo_run           # end-to-end run on small synthetic files
```

## Input data

No data are included. Prepare, on a common regular latitude/longitude grid:

* ECMWF SSRD forecasts, one NetCDF file per initialisation: `<ecmwf_dir>/YYYY/MM/YYYY-MM-DD_*.nc`,
  variable `ssrd` accumulated from the initial time (J m⁻²) at 24-hour steps.
* ERA5 SSRD, one NetCDF file per day: `<era5_dir>/YYYY-MM-DD_daily.nc`, variable `ssrd`. Use
  `era5_scale` in the config to convert to MJ m⁻² day⁻¹.

ERA5 is available from the Copernicus Climate Data Store and ECMWF forecasts from ECMWF, under the
providers' terms.

## Usage

```bash
# edit paths in configs/example.yaml, then
ssrd-blend align        -c configs/example.yaml        # pair forecasts and targets
ssrd-blend climatology  -c configs/example.yaml --cutoff 2023
ssrd-blend fit          -c configs/example.yaml --train-years 2015 2016 2017 2018 2019 2020 2021 2022 2023 \
                        --clim-cutoff 2023 -o work/model.json
ssrd-blend predict      -m work/model.json --ecmwf-dir /path/to/ecmwf_ssrd \
                        --init 2024-07-01 -o work/forecast_2024-07-01.nc
```

`predict` needs only the new ECMWF file. It writes `ssrd_hybrid`, `ssrd_ecmwf` and
`ssrd_climatology` in MJ m⁻² day⁻¹, with dims `init, lead, latitude, longitude`.

## Citation

Please cite this repository using `CITATION.cff`.

## Acknowledgement

This research was supported by Global - Learning & Academic research institution for Master’s·PhD students, and Postdocs(LAMP) Program of the National Research Foundation of Korea(NRF) grant funded by the Ministry of Education (No. RS-2024-00443714).

## License

MIT. See `LICENSE`.

---

## 한국어 요약

ECMWF 아계절 예보와 기후값을 리드별 가중치로 섞어 0–27일 일 일사량(SSRD) 예측을 산출하는 코드다. 가중치와 기후값은 과거 연도로만 맞춘다. 자료는 포함하지 않는다.
