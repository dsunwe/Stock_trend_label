#!/usr/bin/env python3
"""Portable orchestration around unchanged, hash-verified research archives.

Run with the pinned environment: python reproduce.py check|replay|smoke|main|supplement|all
This wrapper does not change the experiment, supply new data, or relax its gates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
ARCHIVES = ROOT / "archives"
PINS = {"numpy": "2.3.5", "pandas": "2.2.3", "scipy": "1.17.0",
        "scikit-learn": "1.8.0", "xgboost": "3.0.5", "joblib": "1.5.3",
        "exchange-calendars": "4.13.2", "matplotlib": "3.10.8"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_file(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root), f"Unsafe manifest path: {relative}")
    require(path.is_file(), f"Missing file: {path}")
    return path


def verify_files(root, files):
    for relative, record in files.items():
        path = checked_file(root, relative)
        expected = record if isinstance(record, str) else record["sha256"]
        require(digest(path) == expected, f"SHA256 mismatch: {path}. Preserve this directory and use a clean package/work directory.")
        if isinstance(record, dict) and "bytes" in record:
            require(path.stat().st_size == record["bytes"], f"Byte count mismatch: {path}")


def environment_check(*, check_only=False):
    require(os.name != "nt" or check_only, "Only the reproduction check supports native Windows. Use WSL2 with Ubuntu for the other commands.")
    require(platform.python_version() == "3.12.14", f"Python 3.12.14 is required; found {platform.python_version()}.")
    failures = []
    versions = {}
    for package, expected in PINS.items():
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
        if versions[package] != expected:
            failures.append(f"{package}: need {expected}, found {versions[package]}")
    require(not failures, "Pinned dependencies differ: " + "; ".join(failures) + ". Install requirements.txt in the Python 3.12.14 environment.")
    require(shutil.which("git"), "Git is required to create local provenance for new main-experiment runs. Install Git, then rerun.")
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


class Runner:
    def __init__(self, args):
        self.args = args
        self.work = args.work_dir.expanduser().resolve()
        require(not self.work.is_relative_to(ARCHIVES) and not ROOT.is_relative_to(self.work),
                "--work-dir must be separate from archives and must not contain the distribution itself. Use local_runs or another new directory.")
        self.stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:6]
        self.logs = self.work / "logs" / (args.command + "_" + self.stamp)
        self.logs.mkdir(parents=True, exist_ok=False)
        self.serial = 0
        self.env = dict(os.environ)
        self.env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg",
                        MPLCONFIGDIR=str(self.work / "matplotlib_cache"))
        if os.name == "nt":
            self.env["PYTHONUTF8"] = "1"
        # Ignore a caller's repository-routing overrides; all Git operations are local.
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
            self.env.pop(key, None)

    def run(self, name, command, cwd=None):
        self.serial += 1
        log = self.logs / f"{self.serial:02d}_{name}.log"
        command = [str(item) for item in command]
        print(f"\n[{name}] {shlex.join(command)}\nLog: {log}", flush=True)
        with log.open("w", encoding="utf-8") as output:
            output.write("Command: " + shlex.join(command) + "\nWorking directory: " + str(cwd or ROOT) + "\n")
            output.flush()
            process = subprocess.Popen(command, cwd=str(cwd or ROOT), env=self.env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding="utf-8", errors="replace", bufsize=1)
            try:
                for line in process.stdout:
                    output.write(line)
                    output.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        require(code == 0, f"{name} exited {code}. See {log}. Existing outputs have been retained; do not erase partial checkpoints to force success. For an incomplete/corrupt checkpoint or statistics directory, choose a NEW --work-dir.")

    def python(self, name, script, *arguments, cwd=None):
        self.run(name, [sys.executable, script, *arguments], cwd=cwd)

    def verify_archives(self):
        reports = {}
        for name in ("main", "supplement"):
            root = ARCHIVES / name
            manifest = read_json(root / "package_manifest.json")
            verify_files(root, manifest["files"])
            reports[name] = {"files_verified": len(manifest["files"]),
                             "manifest_sha256": digest(root / "package_manifest.json")}
            print(f"Verified {name} archive: {len(manifest['files'])} files.", flush=True)
        write_json(self.logs / "archive_verification.json", reports)

    def copy(self, name, destination, mode):
        source = ARCHIVES / name
        destination = Path(destination)
        excluded = {"statistics"} if name == "supplement" else set()
        if name == "supplement" and mode == "refit":
            excluded.add("runs")
        source_files = read_json(source / "package_manifest.json")["files"]
        # Generated diagnostics can change in the workcopy; their Python source cannot.
        immutable = {key: value for key, value in source_files.items()
                     if key.split("/")[0] not in excluded
                     and not (name == "supplement" and key.split("/")[0] in {"diagnostics", "verification"}
                              and not key.endswith(".py"))}
        marker = {"archive": name, "mode": mode, "manifest_sha256": digest(source / "package_manifest.json")}
        marker_path = destination / ".reproduction_workcopy.json"
        if destination.exists():
            require(marker_path.is_file() and read_json(marker_path) == marker,
                    f"Unrecognized/incompatible workcopy: {destination}. Choose a new --work-dir.")
            verify_files(destination, immutable)
            print(f"Reusing verified {mode} workcopy: {destination}", flush=True)
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".copying_" + self.stamp)
        def ignore(directory, names):
            ignored = {"__pycache__", ".git"}.intersection(names)
            if Path(directory).resolve() == source.resolve():
                ignored.update(excluded.intersection(names))
            return ignored
        shutil.copytree(source, temporary, ignore=ignore)
        verify_files(temporary, immutable)
        write_json(temporary / marker_path.name, marker)
        temporary.rename(destination)
        return destination

    def preflight(self, package, name):
        report = self.logs / (name + "_preflight.json")
        self.python(name + "_preflight", package / "code/preflight_l2_s_supplement.py",
                    "--reference-package", package / "reference_snapshot",
                    "--protocol", package / "protocol/supplement_protocol.json",
                    "--freeze-manifest", package / "supplement_freeze_manifest.json",
                    "--report-output", report, cwd=package)
        result = read_json(report)
        require(result.get("checks_passed") is True and result.get("training_ready") is True,
                f"Supplement preflight is NOT training-ready: {result.get('blockers', result)}. See {report}.")
        return result["run_fingerprint"]

    def check(self):
        recovery_verifier = (ROOT / "tools/verify_recovered_inputs_windows.py" if os.name == "nt"
                             else ARCHIVES / "main/scripts/verify_recovered_inputs.py")
        self.python("recovered_inputs", recovery_verifier, "--output", self.logs / "recovered_inputs.json")
        self.python("main_dry_run", ARCHIVES / "main/research/cross_industry/run_experiment.py",
                    "--output", self.work / "check_only_not_fitted", "--workers", self.args.workers, "--dry-run")
        self.preflight(ARCHIVES / "supplement", "supplement")
        print("CHECK PASSED: hashes, exact environment, raw-to-feature/label reconstruction, main dry-run and supplement training_ready. No estimators were fitted.")

    def compare(self, name, reference_run, actual_run, reference_stats=None, actual_stats=None, strict=False):
        output = self.logs / (name + "_comparison.json")
        args = ["--reference-run", reference_run, "--actual-run", actual_run,
                "--output", output, "--label", name, "--tolerance", "1e-12"]
        if reference_stats is not None:
            args += ["--reference-statistics", reference_stats, "--actual-statistics", actual_stats]
        if strict:
            args += ["--strict"]
        self.python(name + "_compare", ROOT / "tools/compare_results.py", *args)
        return output

    def main_publication(self, package, statistics, output):
        self.python("main_tables", package / "scripts/rebuild_paper_tables.py", "--statistics", statistics,
                    "--study", package / "research/cross_industry", "--output", output / "tables")
        self.python("main_figure", package / "scripts/plot_primary_effects.py", "--statistics", statistics,
                    "--output", output / "figures")

    def supplement_publication(self, package, fingerprint):
        self.python("supplement_tables", package / "diagnostics/build_supplement_publication_tables.py",
                    "--run-fingerprint", fingerprint, cwd=package)
        self.python("fold_diagnostic", package / "diagnostics/build_fold_diagnostic.py", cwd=package)
        self.python("supplement_independent_validation", package / "verification/verify_statistics_independently.py",
                    "--root", package, "--run-fingerprint", fingerprint, cwd=package)

    def supplement_inference(self, package, fingerprint):
        run = package / "runs" / fingerprint
        statistics = package / "statistics" / fingerprint
        if not statistics_complete(statistics, run):
            self.python("supplement_inference", package / "code/summarize_l2_s_supplement.py",
                        "--reference-package", package / "reference_snapshot",
                        "--protocol", package / "protocol/supplement_protocol.json",
                        "--freeze", package / "supplement_freeze_manifest.json", "--run", run,
                        "--output", statistics, "--execute-inference", cwd=package)
        require(statistics_complete(statistics, run), "Supplement statistics did not finish.")
        return run, statistics

    def replay(self):
        output = self.work / "replay" / self.stamp
        main = ARCHIVES / "main"
        statistics = output / "main_statistics"
        self.python("main_saved_statistics_replay", main / "scripts/replay_saved_statistics.py", "--output", statistics)
        self.compare("main_saved_prediction_replay", main / "saved_run", main / "saved_run",
                     main / "saved_statistics", statistics, strict=True)
        self.main_publication(main, statistics, output / "main_publication")
        package = self.copy("supplement", output / "supplement", "replay")
        fingerprint = read_json(ARCHIVES / "supplement/package_manifest.json")["run_fingerprint"]
        run, stats = self.supplement_inference(package, fingerprint)
        self.compare("supplement_saved_prediction_replay", ARCHIVES / "supplement/runs" / fingerprint, run,
                     ARCHIVES / "supplement/statistics" / fingerprint, stats, strict=True)
        self.supplement_publication(package, fingerprint)
        table_report = {
            "main": compare_csv_directory(main / "tables", output / "main_publication/tables", "table_*.csv"),
            "supplement": compare_csv_directory(ARCHIVES / "supplement/diagnostics", package / "diagnostics", "table_*.csv"),
            "fold_diagnostic": compare_csv_directory(ARCHIVES / "supplement/diagnostics", package / "diagnostics", "fold_*increments.csv")}
        write_json(self.logs / "replayed_publication_tables.json", table_report)
        require(all(item["within_tolerance"] for item in table_report.values()), "Replayed publication table values differ; see replayed_publication_tables.json.")
        print(f"REPLAY COMPLETE (saved predictions; no new model fits). Output: {output}")

    def prepare_main_git(self, package):
        git = ["git", "-c", "core.hooksPath=/dev/null", "-C", str(package)]
        if not (package / ".git").exists():
            self.run("local_git_init", [*git, "init"])
        head = subprocess.run([*git, "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
                              env=self.env, capture_output=True, encoding="utf-8", errors="replace")
        require(head.returncode in (0, 1), f"Unable to check local provenance at {package}: {head.stderr.strip()}")
        if head.returncode == 1:
            self.run("local_git_name", [*git, "config", "--local", "user.name", "Local Reproduction"])
            self.run("local_git_email", [*git, "config", "--local", "user.email", "reproduction@localhost"])
            self.run("local_git_line_endings", [*git, "config", "--local", "core.autocrlf", "false"])
            self.run("local_git_stage", [*git, "add", "research/cross_industry"])
            self.run("local_git_commit", [*git, "-c", "commit.gpgsign=false", "commit", "-m", "Local frozen study snapshot for reproduction"])
        self.run("local_git_head", [*git, "rev-parse", "HEAD"])

    def main(self, smoke=False):
        label = "smoke" if smoke else "main"
        output = self.work / label
        package = self.copy("main", output / "package", "smoke" if smoke else "refit")
        self.prepare_main_git(package)
        run = output / "run"
        stats = output / "statistics"
        study = package / "research/cross_industry"
        # The frozen main engine treats a missing metadata.json as an unstarted
        # task, even when other task files exist. Preserve such partial tasks.
        if run.exists() and any(run.iterdir()):
            require((run / "run_manifest.json").is_file(),
                    f"Nonempty run has no resumable manifest: {run}. Preserve it and choose a NEW --work-dir.")
            tasks_path = run / "tasks"
            if tasks_path.exists():
                for task_dir in tasks_path.iterdir():
                    require(task_dir.is_dir() and (task_dir / "metadata.json").is_file()
                            and read_json(task_dir / "metadata.json").get("complete") is True,
                            f"Incomplete checkpoint: {task_dir}. Preserve it and choose a NEW --work-dir.")
        validation_args = ["--run", run, "--output", self.logs / (label + "_independent_validation.json")]
        if smoke:
            validation_args += ["--assets", "TSLA"]
        summary_path = run / "run_summary.json"
        completed = False
        if summary_path.exists():
            summary = read_json(summary_path)
            completed = summary.get("complete_for_requested_assets") is True and (
                summary.get("assets") == ["TSLA"] if smoke else summary.get("complete_all_25") is True)
            if completed:
                task_dirs = [p for p in (run / "tasks").iterdir() if p.is_dir()]
                expected_tasks = 66 if smoke else 1650
                require(len(task_dirs) == expected_tasks and all((p / "metadata.json").is_file() for p in task_dirs),
                        f"Completed run has incomplete/unexpected task directories: {run}. Preserve it and choose a NEW --work-dir.")
        if not completed:
            arguments = ["--output", run, "--workers", self.args.workers]
            if smoke:
                arguments += ["--assets", "TSLA"]
            self.python(label + "_fit", study / "run_experiment.py", *arguments, cwd=package)
        # Avoid rewriting a completed main summary: statistics bind its exact hash.
        # Every completed/refitted run is validated below; none is accepted by its
        # complete flag alone. Full validation also reloads all fitted estimators.
        if smoke:
            self.python(label + "_model_validation", study / "validate_experiment.py", *validation_args, cwd=package)
            print(f"SMOKE COMPLETE: TSLA only; genuine fitted models and reload validation, not a full manuscript run. Output: {output}")
            return
        if not statistics_complete(stats, run):
            self.python("main_statistics", study / "summarize_experiment.py", "--run", run, "--output", stats, cwd=package)
        require(statistics_complete(stats, run), "Main statistics did not finish.")
        self.python("main_full_validation", study / "validate_experiment.py", "--run", run, "--stats", stats,
                    "--output", self.logs / "main_full_validation.json", cwd=package)
        self.compare("main_fresh_refit", ARCHIVES / "main/saved_run", run, ARCHIVES / "main/saved_statistics", stats)
        try:
            self.main_publication(package, stats, output / "publication")
        except RuntimeError as exc:
            raise RuntimeError(f"Full main fit/statistics are retained at {output}. Publication builders enforce the archived manuscript's exact significance pattern; if fresh results changed, inspect the comparison and CSVs and revise the manuscript rather than bypassing that guard. {exc}") from exc
        print(f"MAIN FULL RUN COMPLETE (new or verified cached tasks): 25 assets, 1,650 tasks / 19,500 total fits. Output: {output}")

    def supplement(self):
        output = self.work / "supplement"
        package = self.copy("supplement", output / "package", "refit")
        fingerprint = self.preflight(package, "fresh_supplement")
        print("Supplement uses the archived original L1 reference and archived paired resampling indices by design; it does not substitute this machine's main refit.", flush=True)
        self.python("supplement_fit", package / "code/train_l2_s_supplement.py",
                    "--reference-package", package / "reference_snapshot", "--protocol", package / "protocol/supplement_protocol.json",
                    "--freeze-manifest", package / "supplement_freeze_manifest.json", "--output-dir", package / "runs" / fingerprint,
                    "--execute", cwd=package)
        run, stats = self.supplement_inference(package, fingerprint)
        original = read_json(ARCHIVES / "supplement/package_manifest.json")["run_fingerprint"]
        self.compare("supplement_fresh_refit", ARCHIVES / "supplement/runs" / original, run,
                     ARCHIVES / "supplement/statistics" / original, stats)
        self.supplement_publication(package, fingerprint)
        # Frozen verifier narrative describes the archived study. Its numerical
        # checks are recomputed; new CSVs/comparison govern any changed result.
        print("Use the newly computed CSVs and comparison report for numerical conclusions; the unchanged supplement verifier also contains static narrative about the original results.")
        print(f"SUPPLEMENT FULL RUN COMPLETE (new or verified cached tasks): 25 assets, 600 tasks / 7,800 total fits. Output: {output}; run ID: {fingerprint}")


def statistics_complete(directory, run):
    directory, run = Path(directory), Path(run)
    if not directory.exists() or not any(directory.iterdir()):
        return False
    message = f"Incomplete/incompatible statistics at {directory}. Preserve these outputs and choose a NEW --work-dir; this wrapper never silently overwrites statistics."
    require((directory / "metadata.json").is_file(), message)
    meta = read_json(directory / "metadata.json")
    require(meta.get("complete") is True and meta.get("output_files"), message)
    verify_files(directory, meta["output_files"])
    expected = meta.get("training_run_summary_sha256", meta.get("run_summary_sha256"))
    require(expected == digest(run / "run_summary.json"), message + " Run-summary hash differs.")
    require(meta.get("predictions_sha256") == digest(run / "all_predictions.csv"), message + " Prediction hash differs.")
    if "context_predictions_sha256" in meta:
        require(meta["context_predictions_sha256"] == digest(run / "context_predictions.csv"), message + " Context-prediction hash differs.")
    return True


def compare_csv_directory(reference, actual, pattern, tolerance=1e-12):
    """Check regenerated publication CSV text and numbers, ignoring numeric formatting."""
    results = []
    for expected in sorted(Path(reference).glob(pattern)):
        observed = Path(actual) / expected.name
        entry = {"file": expected.name, "within_tolerance": True, "mismatched_cells": 0, "max_absolute_numeric_delta": 0.0}
        if not observed.is_file():
            entry.update(within_tolerance=False, error="missing regenerated table")
        else:
            with expected.open(newline="", encoding="utf-8-sig") as a, observed.open(newline="", encoding="utf-8-sig") as b:
                left, right = list(csv.reader(a)), list(csv.reader(b))
            if len(left) != len(right):
                entry.update(within_tolerance=False, error="row count differs")
            for row_a, row_b in zip(left, right):
                if len(row_a) != len(row_b):
                    entry["within_tolerance"] = False
                    entry["mismatched_cells"] += 1
                    continue
                for a, b in zip(row_a, row_b):
                    if a == b:
                        continue
                    try:
                        av, bv = float(a), float(b)
                        delta = abs(av - bv)
                        match = (math.isnan(av) and math.isnan(bv)) or (math.isfinite(delta) and delta <= tolerance)
                        if math.isfinite(delta):
                            entry["max_absolute_numeric_delta"] = max(entry["max_absolute_numeric_delta"], delta)
                    except ValueError:
                        match = False
                    if not match:
                        entry["mismatched_cells"] += 1
                        entry["within_tolerance"] = False
        results.append(entry)
    return {"within_tolerance": bool(results) and all(r["within_tolerance"] for r in results), "tables": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "replay", "smoke", "main", "supplement", "all"))
    parser.add_argument("--work-dir", type=Path, default=ROOT / "local_runs", help="New outputs/workcopies; default: distribution/local_runs")
    parser.add_argument("--workers", type=int, default=2, help="Main experiment workers only (default: 2); supplement remains serial")
    args = parser.parse_args()
    require(args.workers >= 1, "--workers must be at least 1")
    environment = environment_check(check_only=args.command == "check")
    runner = Runner(args)
    write_json(runner.logs / "environment.json", environment)
    runner.verify_archives()
    if args.command == "all":
        runner.main()
        runner.supplement()
    elif args.command == "smoke":
        runner.main(smoke=True)
    else:
        getattr(runner, args.command)()
    print(f"Logs and comparison reports: {runner.logs}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"\nSTOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
