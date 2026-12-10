"""Collect the tracked worktree inventory and check local deployment artifacts."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tokenize
import xml.etree.ElementTree as ET

from PIL import Image
import pyarrow.parquet as pq
import yaml


RUNTIME = {
    "aihub_phase10_worker", "aihub_suction_phase8_inference",
    "aihub_phase6_inference", "aihub_integrated_inference",
}
SHARED_SPLITS = {
    "aihub_cnn_finetune", "aihub_vision_behavior", "aihub_mask_features", "aihub_vision_features",
    "aihub_state_pairs", "aihub_suction_affordance", "aihub_suction_phase8_grasp",
    "aihub_suction_mask_fusion", "aihub_suction_pointnet", "aihub_suction_phase8_axis",
    "aihub_suction_phase8_roi", "aihub_suction_phase8_product_selection", "aihub_suction_preview",
    "aihub_suction_surface", "aihub_suction_rgbd_pilot",
}
DATA_SPLITS = {"aihub_suction_data"}
PIPELINE = re.compile(r"(?:data|manifest|splits?|verify|fingerprints?|audit)(?:_|$)")
TOKEN = re.compile(r"[\w./-]+", re.UNICODE)
WORKSPACE_PATH = re.compile(r"/workspace/(?:results|models|datasets)(?:/[\w./-]+)*")
XML = {".xml", ".xacro", ".sdf", ".srdf", ".urdf"}
CONFIG = {".yaml", ".yml", ".cfg", ".rviz"}


def role(path, kind):
    if path.stem in RUNTIME or "/runtime/" in path.as_posix():
        return "ACTIVE_RUNTIME", "separate or retain runtime entry point", "frozen observation call chain"
    if path.stem in SHARED_SPLITS:
        return "SHARED_LIBRARY", "split and retain compatibility import", "training and runtime share selected definitions"
    if path.stem in DATA_SPLITS:
        return "DATA_PIPELINE", "split and retain compatibility imports", "ZIP reader is shared by experiment datasets"
    if kind == "Markdown":
        current = path.name in {"AGENTS.md", "DESIGN.md", "README.md", "SUCTION_CELL.md"} and path.parent.name != "robot_eda"
        return "DOCUMENTATION", "revise" if current else "retain", "design or reproduction instructions"
    if kind == "JSON" and path.name in {"gazebo_preview_mapping.json", "gazebo_preview_sources.json", "suction_observation_schema.json"}:
        return "CONFIG", "retain", "scene mapping or deployed data contract"
    if kind in {"CSV", "Parquet", "PNG", "JSON", "Text"}:
        return "RESEARCH_EVIDENCE", "retain", "tracked results or recorded experiment evidence"
    if "robot_learning_interfaces" in path.parts:
        return "ROS_INTERFACE", "retain", "ament interface or package configuration"
    if path.name in {".gitignore", ".gitattributes", "package.xml", "CMakeLists.txt", "setup.cfg"} or path.suffix in CONFIG:
        return "CONFIG", "retain", "repository, build or deployment configuration"
    if "ros2_ws" in path.parts:
        split = path.name in {"episode.py", "perception.py"}
        return "SIMULATION", "split" if split else "retain", "ROS or simulator source, tool or scene"
    if kind in {"Python", "Notebook"} and PIPELINE.search(path.stem):
        return "DATA_PIPELINE", "retain", "data or validation entry point identified by source and filename"
    return "RESEARCH_REPRODUCTION", "retain", "existing experiment or practice source"


def python_info(source):
    tree = ast.parse(source)
    defs = []
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append(f"{node.name}@{node.lineno}")
        if isinstance(node, ast.Import):
            imports.extend(item.name for item in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    entry = any(isinstance(node, ast.If) and "__name__" in ast.unparse(node.test) for node in tree.body)
    calls = sorted({ast.unparse(node.func) for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and ast.unparse(node.func).split(".")[-1] in
                    {"__import__", "import_module", "run_path", "Popen", "system"}})
    return defs, imports, entry, calls


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(file):
    kind = file.suffix
    if file.name == "CMakeLists.txt":
        kind = "CMake"
    if file.parent.name == "scripts" and kind == "":
        kind = "Executable"
    names = {".py": "Python", ".cpp": "C++", ".sh": "Shell", ".md": "Markdown",
             ".ipynb": "Notebook", ".json": "JSON", ".csv": "CSV", ".parquet": "Parquet",
             ".png": "PNG", ".txt": "Text", ".msg": "ROS msg", ".srv": "ROS srv", ".action": "ROS action"}
    name = names.get(kind, kind.lstrip(".") or "Git config")
    details = ""
    source = ""
    imports, definitions, control = [], [], []
    try:
        if kind == ".png":
            with Image.open(file) as im:
                details = f"{im.format} {im.width}×{im.height} {im.mode}"
                im.verify()
        elif kind == ".parquet":
            parquet = pq.ParquetFile(file)
            details = f"{parquet.metadata.num_rows} rows; {parquet.schema_arrow.names}"
        elif kind == ".csv":
            with file.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                widths = Counter(map(len, reader))
            details = f"{sum(widths.values())} rows; columns={header}"
            if set(widths) - {len(header)}:
                details += f"; varying row widths={dict(widths)}"
        else:
            if kind == ".py":
                with tokenize.open(file) as stream:
                    source = stream.read()
            else:
                source = file.read_text(encoding="utf-8-sig")
            details = f"{len(source.splitlines())} lines"
            if kind == ".py" or source.startswith("#!/usr/bin/env python"):
                definitions, imports, entry, control = python_info(source)
                details += f"; __main__={entry}"
            elif kind == ".sh" or source.startswith("#!/usr/bin/env bash"):
                subprocess.run(["bash", "-n", str(file)], check=True, capture_output=True)
            elif kind == ".json":
                value = json.loads(source)
                details += f"; {type(value).__name__}; " + (f"keys={list(value)}" if isinstance(value, dict) else f"size={len(value)}")
            elif kind == ".ipynb":
                value = json.loads(source)
                cells = [cell for cell in value["cells"] if cell["cell_type"] == "code"]
                details = f'{len(value["cells"])} cells; {len(cells)} code; {sum(bool(c.get("outputs")) for c in cells)} output-bearing'
                source = "\n".join("".join(cell["source"]) for cell in value["cells"])
                for index, cell in enumerate(cells, 1):
                    code = "\n".join(line for line in "".join(cell["source"]).splitlines()
                                     if not line.lstrip().startswith(("%", "!", "?")))
                    try:
                        defs, modules, _, calls = python_info(code)
                    except SyntaxError:
                        control.append(f"cell {index} contains IPython or non-Python syntax")
                    else:
                        definitions.extend(defs)
                        imports.extend(modules)
                        control.extend(calls)
            elif kind in XML:
                details += f"; XML root={ET.fromstring(source).tag}"
            elif kind in CONFIG and kind != ".cfg":
                docs = list(yaml.safe_load_all(source))
                details += f"; {len(docs)} YAML documents"
            elif kind == ".cpp":
                definitions = re.findall(r"\b(?:class|struct)\s+(\w+)", source)
                definitions.extend(re.findall(r"\b(\w+)\s*\([^;{}]*\)\s*(?:override\s*)?\{", source))
    except (ValueError, TypeError, SyntaxError, KeyError, OSError, ET.ParseError, csv.Error,
            yaml.YAMLError, subprocess.CalledProcessError) as error:
        return name, source, definitions, imports, control, f"REVIEW: {type(error).__name__}: {error}"
    return name, source, definitions, imports, control, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ledger", action="append", default=[], type=Path)
    args = parser.parse_args()
    files = [Path(path) for path in subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0") if path]
    names = defaultdict(set)
    for path in files:
        names[path.name].add(path)
        if path.suffix == ".py":
            names[path.stem].add(path)
    records = {}
    reversed_refs = defaultdict(set)
    for path in files:
        kind, source, definitions, imports, control, details = inspect(path)
        references = set()
        unresolved = set()
        for token in set(TOKEN.findall(source)):
            token = token.rstrip(".")
            if not token:
                continue
            if token in names:
                references.update(names[token])
            elif "/" in token:
                leaf = Path(token).name
                if leaf in names and leaf not in {"README.md", "package.xml", "setup.py", "CMakeLists.txt"}:
                    references.update(names[leaf])
                elif leaf.endswith((".ipynb", ".parquet", ".csv", ".joblib", ".pt", ".pth", ".mcap")):
                    unresolved.add(token)
        references.discard(path)
        for ref in references:
            reversed_refs[ref].add(path)
        category, decision, reason = role(path, kind)
        if category in {"ACTIVE_RUNTIME", "SHARED_LIBRARY"}:
            active = "phase 10 direct or transitive"
        elif "ros2_ws" in path.parts and "src" in path.parts:
            active = "phase 10 package" if "suction_sim" in path.parts else "legacy ROS package"
        else:
            active = "no"
        records[path] = dict(path=path, type=kind, module="/".join(path.parts[:3]), category=category,
                             active=active,
                             symbols="; ".join(definitions), imports="; ".join(sorted(set(imports))),
                             references="; ".join(map(str, sorted(references))),
                             external_paths="; ".join(sorted(set(WORKSPACE_PATH.findall(source)) | unresolved)),
                             dynamic_calls="; ".join(sorted(set(control))),
                             decision=decision, rationale=reason, checks=details,
                             reviewed="manual follow-up" if details.startswith("REVIEW:") else "content and structure read",
                             bytes=path.stat().st_size, sha256=sha256(path))
    for path in files:
        records[path]["referenced_by"] = "; ".join(map(str, sorted(reversed_refs[path])))
    for ledger in args.ledger:
        for key, value in json.loads(ledger.read_text()).items():
            file = Path(value["path"])
            local_type = file.suffix
            details = "phase 10 deployment hash"
            if file.is_file():
                observed = sha256(file)
                status = "SHA-256 verified" if observed == value["sha256"] else "SHA-256 mismatch"
                if local_type == ".parquet":
                    parquet = pq.ParquetFile(file)
                    details += f"; {parquet.metadata.num_rows} rows; columns={parquet.schema_arrow.names}"
            else:
                observed = ""
                status = "BLOCKED: file missing"
            records[file] = dict(path=file, type=local_type, module="frozen deployment", category="LOCAL_ONLY",
                                 active="phase 10 ledger", decision="retain", rationale=key, checks=details,
                                 reviewed=status, bytes=file.stat().st_size if file.is_file() else "", sha256=observed,
                                 referenced_by=ledger)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records.values())
    print(f"{len(files)} tracked; {len(records) - len(files)} local dependencies")
    for kind, count in Counter(item["type"] for item in records.values() if item["category"] != "LOCAL_ONLY").most_common():
        print(kind, count)
    for item in records.values():
        if item["reviewed"] not in {"content and structure read", "SHA-256 verified"}:
            print(item["path"], item["reviewed"], item["checks"])


if __name__ == "__main__":
    main()
