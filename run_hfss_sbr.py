"""Build and solve HFSS SBR+ rough-surface realizations."""

import argparse
import csv
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from ansys.aedt.core import Desktop, Hfss, settings
from ansys.aedt.core.generic.constants import IncidentWaveType


PTD_UTD_SETTINGS = {
    "off": "None",
    "ptd": "PTD Correction",
    "ptd-utd": "PTD Correction + UTD Rays",
}


def require(result, action):
    if not result:
        raise RuntimeError(f"HFSS could not {action}. See the AEDT messages for details.")
    return result


def build_model(hfss, stl, height_m, frequency_hz, permittivity, stl_unit, field, *, max_bounces=5, ptd_utd="off"):
    modeler = hfss.modeler
    modeler.model_units = "meter"
    original_objects = set(modeler.object_names)
    require(
        modeler.import_3d_cad(
            stl,
            create_lightweight_part=True,
            create_group=False,
            merge_planar_faces=False,
            input_file_unit=stl_unit,
        ),
        f"import {stl.name}",
    )
    surface = sorted(set(modeler.object_names) - original_objects)
    require(surface, "find the imported surface")

    material = require(hfss.materials.add_material("RoughDielectric"), "create the material")
    material.permittivity = permittivity
    require(
        hfss.assign_layered_impedance(
            surface,
            is_two_side=False,
            material=material.name,
            thickness=["Infinite"],
            name="DielectricHalfSpace",
        ),
        "assign the layered impedance",
    )

    hfss["h"] = f"{height_m}meter"
    # Local X = -global Z and local Y = global Y, so local Z = global X.
    dipole_cs = require(
        modeler.create_coordinate_system(
            origin=[0, 0, "h"],
            x_pointing=[0, 0, -1],
            y_pointing=[0, 1, 0],
            name="DipoleCS",
        ),
        "create the dipole coordinate system",
    )
    require(
        hfss.create_sbr_antenna("Short Dipole", target_cs=dipole_cs.name, name="ShortDipoleX"),
        "create the short dipole",
    )
    (source,) = hfss.excitation_names
    field_type = IncidentWaveType.Total if field == "total" else IncidentWaveType.Scattered
    require(
        hfss.edit_sources({source: ("1W", "0deg")}, incident_wave=field_type),
        "set the dipole power and field type",
    )

    sphere = require(
        hfss.insert_infinite_sphere(
            phi_start=0,
            phi_stop=0,
            phi_step=1,
            theta_start=0,
            theta_stop=0,
            theta_step=1,
            name="GlobalPlusZ",
        ),
        "create the far-field observation",
    )
    setup = require(
        hfss.create_setup(
            name="SBRSetup",
            RadiationSetup=sphere.name,
            ComputeFarFields=True,
            MaxNumberOfBounces=max_bounces,
            PTDUTDSimulationSettings=PTD_UTD_SETTINGS[ptd_utd],
        ),
        "create the SBR+ setup",
    )
    require(
        setup.add_subrange("SinglePoints", frequency_hz, unit="Hz", clear=True),
        "set the solve frequency",
    )
    return setup, sphere


def read_far_field(hfss, setup, sphere):
    data = require(
        hfss.post.get_solution_data(
            expressions="rETotal",
            setup_sweep_name=f"{setup.name} : Sweep",
            report_category="Far Fields",
            context=sphere.name,
            variations={"Freq": ["All"], "Phi": ["0deg"], "Theta": ["0deg"]},
            primary_sweep_variable="Freq",
        ),
        "retrieve rETotal",
    )
    frequency, values = require(
        data.get_expression_data("rETotal", formula="mag", convert_to_si=True),
        "read the far-field magnitude",
    )
    if values is None or len(values) != 1 or not math.isfinite(values[0]):
        raise RuntimeError("Expected one finite rETotal sample at Phi=0 and Theta=0.")
    return frequency[0], values[0]


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def release_session(desktop):
    if desktop is None:
        return True
    # An unresponsive server may fail while enumerating its open projects.
    for close_projects in (True, False):
        try:
            require(desktop.release_desktop(close_projects=close_projects), "release the AEDT session")
            return True
        except Exception as error:
            print(f"Warning: AEDT session cleanup failed: {error}", file=sys.stderr, flush=True)
    return False


def run_surface(desktop, stl, project, args):
    print(f"Processing {stl.name}", flush=True)
    project.parent.mkdir(parents=True, exist_ok=True)
    hfss = Hfss(
        design="RoughSurface",
        solution_type="SBR+",
        version=args.aedt_version,
        non_graphical=True,
        aedt_process_id=desktop.aedt_process_id,
    )
    # Save under its final path before PyAEDT reads project metadata.
    require(hfss.save_project(project, overwrite=False), "create the project file")
    setup, sphere = build_model(
        hfss,
        stl,
        args.height_m,
        args.frequency_hz,
        args.permittivity,
        args.stl_unit,
        args.field,
        max_bounces=args.max_bounces,
        ptd_utd=args.ptd_utd,
    )
    require(hfss.save_project(), "save the project")
    print(f"Saved {project}", flush=True)

    row = None
    if not args.build_only:
        if setup.name not in (hfss.setup_names or []):
            raise RuntimeError(f"HFSS did not return setup {setup.name!r} for this project.")
        require(hfss.analyze_setup(setup.name), "solve the SBR+ setup")
        frequency, value = read_far_field(hfss, setup, sphere)
        if not math.isclose(frequency, args.frequency_hz):
            raise RuntimeError(f"Expected {args.frequency_hz} Hz, got {frequency} Hz.")
        require(hfss.save_project(), "save the solved project")
        row = [frequency, 0, 0, args.field, value]
    require(hfss.close_project(save=False), "close the project")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stl", type=Path, help="Path to one STL or a directory of STLs")
    parser.add_argument("--height-m", type=positive_float, required=True, help="Dipole height in meters")
    parser.add_argument("--frequency-hz", type=positive_float, default=30e6, help="Solve frequency in Hz")
    parser.add_argument("--max-bounces", type=positive_int, default=5, help="Maximum SBR+ ray bounces (default: 5)")
    parser.add_argument("--ptd-utd", choices=PTD_UTD_SETTINGS, default="off", help="Wedge correction mode (default: off)")
    parser.add_argument("--permittivity", type=positive_float, default=8 / 3.15, help="Relative permittivity")
    parser.add_argument("--stl-unit", default="meter", help="AEDT unit of STL vertex coordinates (default: meter)")
    parser.add_argument(
        "--field",
        choices=("total", "scattered"),
        default="total",
        help="Field to use for rETotal (default: total)",
    )
    parser.add_argument("--aedt-version", default="2025.2", help="Installed AEDT release (default: 2025.2)")
    parser.add_argument("--output-dir", type=Path, help="Directory for the HFSS projects and CSV")
    parser.add_argument("--build-only", action="store_true", help="Save the projects without running the solver")
    args = parser.parse_args()

    source = args.stl.resolve()
    batch = source.is_dir()
    if batch:
        stls = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".stl")
        if not stls:
            parser.error(f"No STL files found in {source}.")
    elif source.is_file() and source.suffix.lower() == ".stl":
        stls = [source]
    else:
        parser.error(f"Expected an existing STL file or directory. Received {source}")

    output_name = source.name if batch else source.stem
    output = (args.output_dir or Path(__file__).parent / "hfss_data" / output_name).resolve()
    projects = [(output / stl.stem if batch else output) / "rough_surface.aedt" for stl in stls]
    if len(set(projects)) != len(projects):
        parser.error("Each STL in the directory must have a distinct filename stem.")
    csv_path = output / "rETotal.csv"
    failures_path = output / "failed_cases.csv"
    if csv_path.exists() or failures_path.exists() or any(project.exists() for project in projects):
        parser.error(f"Output already exists in {output}. Choose a different --output-dir.")
    output.mkdir(parents=True, exist_ok=True)

    desktop = None
    failed_count = 0
    release_on_exception = settings.release_on_exception
    # Keep cleanup under the batch's control when a PyAEDT call raises.
    settings.release_on_exception = False
    try:
        csv_context = nullcontext() if args.build_only else csv_path.open("x", newline="", encoding="utf-8")
        with csv_context as stream:
            if stream is not None:
                writer = csv.writer(stream)
                columns = ["frequency_hz", "phi_deg", "theta_deg", "field", "rETotal_V"]
                writer.writerow(["stl_file", *columns] if batch else columns)
            for stl, project in zip(stls, projects):
                started = perf_counter()
                if desktop is None:
                    desktop = Desktop(version=args.aedt_version, non_graphical=True, new_desktop=True)
                try:
                    row = run_surface(desktop, stl, project, args)
                except Exception as error:
                    detail = f"{type(error).__name__}: {error}"
                    print(f"Failed {stl.name}: {detail}", file=sys.stderr, flush=True)
                    with failures_path.open("a" if failed_count else "x", newline="", encoding="utf-8") as failures:
                        failure_writer = csv.writer(failures)
                        if not failed_count:
                            failure_writer.writerow(["stl_file", "project", "error"])
                        failure_writer.writerow([stl.name, str(project), detail])
                    failed_count += 1
                    release_session(desktop)
                    desktop = None
                    continue
                if stream is not None:
                    writer.writerow([stl.name, *row] if batch else row)
                    stream.flush()
                print(f"Finished {stl.name} in {perf_counter() - started:.1f} s.", flush=True)
        if not args.build_only:
            print(f"Saved {len(stls) - failed_count} result(s) to {csv_path}", flush=True)
        if failed_count:
            print(f"{failed_count} case(s) failed. See {failures_path}", file=sys.stderr, flush=True)
    finally:
        try:
            released = release_session(desktop)
        finally:
            settings.release_on_exception = release_on_exception
    return int(failed_count > 0 or not released)


if __name__ == "__main__":
    sys.exit(main())
