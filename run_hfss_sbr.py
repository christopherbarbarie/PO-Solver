"""Build and solve HFSS SBR+ rough-surface realizations."""

import argparse
import csv
import io
import math
import re
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

from ansys.aedt.core import Desktop, Hfss, settings
from ansys.aedt.core.generic.constants import IncidentWaveType


PTD_UTD_SETTINGS = {
    "off": "None",
    "ptd": "PTD Correction",
    "ptd-utd": "PTD Correction + UTD Rays",
}
RESULT_COLUMNS = ["frequency_hz", "phi_deg", "theta_deg", "field", "rETotal_V"]
BATCH_RESULT_COLUMNS = ["stl_file", *RESULT_COLUMNS]
FIELD_COMPONENTS = ("rETheta", "rEPhi")
FIELD_COMPONENT_COLUMNS = [
    f"{component}_{part}_V"
    for component in FIELD_COMPONENTS
    for part in ("mag", "real", "imag")
]
NEAR_FIELD_EXPRESSIONS = ("NearEX", "NearEY", "NearETotal")
NEAR_FIELD_COLUMNS = [f"{expression}_mag_V_per_m" for expression in NEAR_FIELD_EXPRESSIONS]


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
    setup = create_sbr_setup(hfss, "SBRSetup", sphere, frequency_hz, max_bounces, ptd_utd)
    return setup, sphere


def create_sbr_setup(hfss, name, observation, frequency_hz, max_bounces, ptd_utd, *, near_field=False):
    setup = require(
        hfss.create_setup(
            name=name,
            RadiationSetup=observation.name,
            ComputeFarFields=True,
            MaxNumberOfBounces=max_bounces,
            PTDUTDSimulationSettings=PTD_UTD_SETTINGS[ptd_utd],
        ),
        f"create the SBR+ setup {name}",
    )
    if near_field:
        # This AEDT property is absent from PyAEDT's SBR+ setup template.
        require(setup.update({"RadiationSetupIsNearField": True}), f"set the near-field domain for {name}")
    require(
        setup.add_subrange("SinglePoints", frequency_hz, unit="Hz", clear=True),
        f"set the solve frequency for {name}",
    )
    return setup


def build_near_field(hfss, args):
    observation_cs = require(
        hfss.modeler.create_coordinate_system(
            origin=[0, 0, "h"],
            reference_cs="Global",
            x_pointing=[1, 0, 0],
            y_pointing=[0, 1, 0],
            name="DipoleHeightCS",
        ),
        "create the translated near-field coordinate system",
    )
    rectangle = require(
        hfss.insert_near_field_rectangle(
            u_length=1,
            v_length=1,
            u_samples=11,
            v_samples=11,
            units="meter",
            custom_coordinate_system=observation_cs.name,
            name="DipoleHeightRectangle",
        ),
        "create the near-field rectangle",
    )
    setup = create_sbr_setup(
        hfss, "SBRNearField", rectangle, args.frequency_hz, args.max_bounces, args.ptd_utd, near_field=True
    )
    return setup, rectangle


def read_field_sample(data, expression, formula, location="Phi=0 and Theta=0"):
    frequency, values = require(
        data.get_expression_data(expression, formula=formula, convert_to_si=True),
        f"read {formula}({expression})",
    )
    if any(
        samples is None or len(samples) != 1 or not math.isfinite(samples[0])
        for samples in (frequency, values)
    ):
        raise RuntimeError(f"Expected one finite {formula}({expression}) sample at {location}.")
    return frequency[0], values[0]


def read_far_field(hfss, setup, sphere, field_components=True):
    expressions = ["rETotal", *FIELD_COMPONENTS] if field_components else ["rETotal"]
    data = require(
        hfss.post.get_solution_data(
            expressions=expressions,
            setup_sweep_name=f"{setup.name} : Sweep",
            report_category="Far Fields",
            context=sphere.name,
            variations={"Freq": ["All"], "Phi": ["0deg"], "Theta": ["0deg"]},
            primary_sweep_variable="Freq",
        ),
        "retrieve the far-field quantities",
    )
    frequency, total = read_field_sample(data, "rETotal", "mag")
    values = [total]
    for component in expressions[1:]:
        real_frequency, real = read_field_sample(data, component, "real")
        imag_frequency, imag = read_field_sample(data, component, "imag")
        if not (math.isclose(real_frequency, frequency) and math.isclose(imag_frequency, frequency)):
            raise RuntimeError(f"{component} was returned at a different frequency than rETotal.")
        values.extend((math.hypot(real, imag), real, imag))
    return frequency, values


def read_near_field(hfss, setup, rectangle, frequency_hz):
    data = require(
        hfss.post.get_solution_data(
            expressions=list(NEAR_FIELD_EXPRESSIONS),
            setup_sweep_name=f"{setup.name} : Sweep",
            report_category="Near Fields",
            context=rectangle.name,
            variations={"Freq": ["All"], "_u": ["All"], "_v": ["All"]},
            primary_sweep_variable="Freq",
        ),
        "retrieve the near-field quantities",
    )
    for axis in ("_u", "_v"):
        center = [value for value in data.intrinsics.get(axis, ()) if math.isclose(value, 0, abs_tol=1e-9)]
        if len(center) != 1:
            raise RuntimeError(f"Expected one near-field grid coordinate at {axis}=0.")
        # Use the solver's sampled value for PyAEDT's exact intrinsic lookup.
        data.active_intrinsic[axis] = center[0]

    values = []
    for expression in NEAR_FIELD_EXPRESSIONS:
        frequency, value = read_field_sample(data, expression, "mag", location="u=0 and v=0")
        if not math.isclose(frequency, frequency_hz):
            raise RuntimeError(f"Expected {expression} at {frequency_hz} Hz, got {frequency} Hz.")
        values.append(value)
    return values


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


def stl_sort_key(path):
    parts = re.split(r"([0-9]+)", path.name.casefold())
    return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), path.name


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


@contextmanager
def open_results(path, resume):
    with path.open("r+" if resume else "x+", newline="", encoding="utf-8") as stream:
        # Closing the file releases the lock, including after a process crash.
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


def read_completed_cases(stream, stls, args):
    contents = stream.read()
    reader = csv.DictReader(io.StringIO(contents, newline=""), strict=True)
    columns = reader.fieldnames or []
    has_near_field = columns[-len(NEAR_FIELD_COLUMNS):] == NEAR_FIELD_COLUMNS
    far_columns = columns[:-len(NEAR_FIELD_COLUMNS)] if has_near_field else columns
    component_columns = [*BATCH_RESULT_COLUMNS, *FIELD_COMPONENT_COLUMNS]
    if far_columns not in (BATCH_RESULT_COLUMNS, component_columns):
        raise ValueError("The existing results CSV has an unexpected header.")
    has_components = far_columns == component_columns
    if args.field_components is not None and args.field_components != has_components:
        raise ValueError("The CSV header does not match the requested columns. Check the --field-components setting.")
    if args.near_field and not has_near_field:
        raise ValueError("This CSV lacks near-field columns. Choose a new --output-dir for a paired run.")
    if has_near_field and args.field != "scattered":
        raise ValueError("Paired near- and far-field runs require --field scattered.")
    if not contents.endswith(("\n", "\r")):
        raise ValueError("The existing results CSV has an incomplete final line.")

    expected_names = {stl.name.casefold() for stl in stls}
    field_columns = columns[columns.index("rETotal_V"):]
    completed = set()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Malformed result on CSV line {reader.line_num}.")
        name = row["stl_file"].casefold()
        if name not in expected_names or name in completed:
            raise ValueError(f"Unexpected or duplicate STL in the existing results: {row['stl_file']!r}.")
        if (
            row["field"] != args.field
            or not math.isclose(float(row["frequency_hz"]), args.frequency_hz)
            or float(row["phi_deg"]) != 0
            or float(row["theta_deg"]) != 0
            or any(not math.isfinite(float(row[column])) for column in field_columns)
        ):
            raise ValueError(f"Existing result for {row['stl_file']} has different settings or invalid data.")
        completed.add(name)
    stream.seek(0, io.SEEK_END)
    return completed, has_components, has_near_field


def retry_project_path(project):
    if not project.parent.exists():
        return project
    attempt = 1
    while (project.parent / f"retry_{attempt}").exists():
        attempt += 1
    return project.parent / f"retry_{attempt}" / project.name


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
    if args.near_field:
        near_setup, rectangle = build_near_field(hfss, args)
    require(hfss.save_project(), "save the project")
    print(f"Saved {project}", flush=True)

    row = None
    if not args.build_only:
        if setup.name not in (hfss.setup_names or []):
            raise RuntimeError(f"HFSS did not return setup {setup.name!r} for this project.")
        require(hfss.analyze_setup(setup.name), "solve the SBR+ setup")
        frequency, values = read_far_field(hfss, setup, sphere, args.field_components)
        if not math.isclose(frequency, args.frequency_hz):
            raise RuntimeError(f"Expected {args.frequency_hz} Hz, got {frequency} Hz.")
        if args.near_field:
            if near_setup.name not in (hfss.setup_names or []):
                raise RuntimeError(f"HFSS did not return setup {near_setup.name!r} for this project.")
            require(hfss.analyze_setup(near_setup.name), "solve the SBR+ near-field setup")
            values.extend(read_near_field(hfss, near_setup, rectangle, frequency))
        require(hfss.save_project(), "save the solved project")
        row = [frequency, 0, 0, args.field, *values]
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
    parser.add_argument(
        "--field-components",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Save rETheta and rEPhi (default for new runs, resume follows the existing CSV)",
    )
    parser.add_argument("--near-field", action="store_true", help="Also save scattered E at the dipole location")
    parser.add_argument("--aedt-version", default="2025.2", help="Installed AEDT release (default: 2025.2)")
    parser.add_argument("--output-dir", type=Path, help="Directory for the HFSS projects and CSV")
    parser.add_argument("--build-only", action="store_true", help="Save the projects without running the solver")
    parser.add_argument("--max-files", type=positive_int, help="Use at most this many STLs in numeric filename order")
    parser.add_argument("--resume", action="store_true", help="Append missing STL results to an existing batch CSV")
    args = parser.parse_args()
    if args.near_field and args.field != "scattered":
        parser.error("--near-field requires --field scattered because the observation point is at the dipole.")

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

    available_stls = stls
    if args.max_files is not None:
        stls = sorted(available_stls, key=stl_sort_key)[:args.max_files]

    output_name = source.name if batch else source.stem
    output = (args.output_dir or Path(__file__).parent / "hfss_data" / output_name).resolve()
    projects = [(output / stl.stem if batch else output) / "rough_surface.aedt" for stl in stls]
    if len(set(projects)) != len(projects):
        parser.error("Each STL in the directory must have a distinct filename stem.")
    csv_path = output / "rETotal.csv"
    failures_path = output / "failed_cases.csv"
    if args.resume:
        if not batch or args.build_only or args.output_dir is None or not csv_path.is_file():
            parser.error("--resume requires an STL directory and --output-dir with an existing batch rETotal.csv.")
    elif csv_path.exists() or failures_path.exists() or any(project.exists() for project in projects):
        parser.error(f"Output already exists in {output}. Choose a different --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    desktop = None
    failed_count = 0
    release_on_exception = settings.release_on_exception
    # Keep cleanup under the batch's control when a PyAEDT call raises.
    settings.release_on_exception = False
    try:
        cases = list(zip(stls, projects))
        csv_context = nullcontext() if args.build_only else open_results(csv_path, args.resume)
        with csv_context as stream:
            if args.resume:
                try:
                    completed, args.field_components, args.near_field = read_completed_cases(
                        stream, available_stls, args
                    )
                except (ValueError, TypeError, csv.Error) as error:
                    parser.error(f"Cannot resume {csv_path}. {error}")
                cases = [(stl, project) for stl, project in cases if stl.name.casefold() not in completed]
                print(f"Resuming with {len(stls) - len(cases)} completed and {len(cases)} pending case(s).", flush=True)
            elif args.field_components is None:
                args.field_components = True
            if stream is not None:
                writer = csv.writer(stream)
                if not args.resume:
                    columns = BATCH_RESULT_COLUMNS if batch else RESULT_COLUMNS
                    if args.field_components:
                        columns = [*columns, *FIELD_COMPONENT_COLUMNS]
                    if args.near_field:
                        columns = [*columns, *NEAR_FIELD_COLUMNS]
                    writer.writerow(columns)
                    stream.flush()
            for stl, project in cases:
                started = perf_counter()
                if desktop is None:
                    desktop = Desktop(version=args.aedt_version, non_graphical=True, new_desktop=True)
                try:
                    if args.resume:
                        project = retry_project_path(project)
                    row = run_surface(desktop, stl, project, args)
                except Exception as error:
                    detail = f"{type(error).__name__}: {error}"
                    print(f"Failed {stl.name}: {detail}", file=sys.stderr, flush=True)
                    with failures_path.open("a", newline="", encoding="utf-8") as failures:
                        failure_writer = csv.writer(failures)
                        if failures.tell() == 0:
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
            print(f"Saved {len(cases) - failed_count} result(s) to {csv_path}", flush=True)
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
