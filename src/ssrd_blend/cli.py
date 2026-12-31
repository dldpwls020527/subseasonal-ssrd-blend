"""Command-line interface: ``ssrd-blend <command> ...``."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .align import build_aligned, ecmwf_path, find_inits, load_aligned
from .climatology import climatology_path, load_or_fit
from .config import grid_of, load_config
from .model import fit_model, load_model, predict, save_model


def cmd_align(a):
    cfg = load_config(a.config)
    p, al = cfg["paths"], cfg["align"]
    inits = find_inits(p["ecmwf_dir"], tuple(al["years"]), al["subsample_every"])
    if a.limit:
        inits = inits[:a.limit]
    build_aligned(p["ecmwf_dir"], p["era5_dir"], grid_of(cfg), years=tuple(al["years"]),
                  era5_scale=al["era5_scale"], init_offset_days=al["init_offset_days"],
                  nlead=al["nlead"], inits=inits, out=p["aligned"])


def cmd_climatology(a):
    cfg = load_config(a.config)
    aligned = load_aligned(cfg["paths"]["aligned"])
    h = cfg["climatology"]["n_harmonics"]
    for y in a.cutoff:
        load_or_fit(aligned, y, cfg["paths"]["work_dir"], h, rebuild=a.rebuild)
        print(climatology_path(cfg["paths"]["work_dir"], y, h))


def cmd_fit(a):
    cfg = load_config(a.config)
    model = fit_model(load_aligned(cfg["paths"]["aligned"]), a.train_years, a.clim_cutoff,
                      cfg["paths"]["work_dir"], grid_spec=cfg["grid"],
                      n_harmonics=cfg["climatology"]["n_harmonics"])
    save_model(model, a.output)
    print(f"alpha: " + " ".join(f"{x:.2f}" for x in model["alpha"]))
    print(f"wrote {a.output}")


def cmd_predict(a):
    model = load_model(a.model)
    files = {}
    for init in a.init:
        f = ecmwf_path(a.ecmwf_dir, init)
        if f is None:
            raise SystemExit(f"no ECMWF file for {init} under {a.ecmwf_dir}")
        files[init] = f
    ds = predict(model, files, init_offset_days=a.init_offset_days, allow_in_sample=a.allow_in_sample)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(a.output)
    print(f"wrote {a.output}: {len(files)} init(s)")


def cmd_demo(a):
    from .demo import run_demo
    run_demo(a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ssrd-blend", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("align", help="pair ECMWF forecasts with ERA5 targets")
    s.add_argument("-c", "--config", required=True)
    s.add_argument("--limit", type=int, help="only the first N initialisations (testing)")
    s.set_defaults(func=cmd_align)

    s = sub.add_parser("climatology", help="fit the causal harmonic climatology")
    s.add_argument("-c", "--config", required=True)
    s.add_argument("--cutoff", type=int, nargs="+", required=True)
    s.add_argument("--rebuild", action="store_true")
    s.set_defaults(func=cmd_climatology)

    s = sub.add_parser("fit", help="fit the blend on training years and save it")
    s.add_argument("-c", "--config", required=True)
    s.add_argument("--train-years", type=int, nargs="+", required=True)
    s.add_argument("--clim-cutoff", type=int, required=True)
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=cmd_fit)

    s = sub.add_parser("predict", help="hybrid forecast for new ECMWF initialisations")
    s.add_argument("-m", "--model", required=True)
    s.add_argument("--ecmwf-dir", required=True)
    s.add_argument("--init", nargs="+", required=True, help="ISO dates, e.g. 2024-07-01")
    s.add_argument("--init-offset-days", type=int, default=0)
    s.add_argument("--allow-in-sample", action="store_true")
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("demo", help="end-to-end run on small synthetic data")
    s.add_argument("--out", default="demo_run")
    s.set_defaults(func=cmd_demo)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
