"""AI Hub 로봇 프레임 JSON 탐색 및 전처리."""
import argparse
import csv
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median

from matplotlib import pyplot as plt, font_manager

JOINTS = tuple(f"j{i}" for i in range(1, 7))
MATRICES = {
    "robot_tf": ("robot_tf", "tf_4x4"),
    **{corner: ("chessboard_tf", f"{corner}_tf_4x4")
       for corner in ("leftbottom", "lefttop", "rightbottom", "righttop")},
}
LABELS = {
    "product": ("object_name",),
    "behavior": ("robot_behaviors",),
    "speed": ("robot_speed",),
    "trajectory": ("robot_trajectory",),
    "video_id": ("data_key", "video"),
    "image_name": ("image_file_name",),
}
COORDS = tuple(f"{name}_{axis}" for name in MATRICES for axis in "xyz")
NUMERIC = JOINTS + COORDS
DUPLICATES = ("joint_vector", *MATRICES)
FRAME_KEYS = ("source_file", *LABELS, "timestamp_raw", "timestamp")
COLUMNS = (*FRAME_KEYS, *NUMERIC, *DUPLICATES)
MISSING = object()
TOLERANCE = 1e-6


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def read_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def files_in(root):
    def raise_error(error):
        raise error

    for directory, subdirs, files in os.walk(root, onerror=raise_error):
        subdirs.sort()
        for name in sorted(files):
            path = Path(directory) / name
            if path.suffix.lower() == ".json" and not path.is_symlink():
                yield path


def field(obj, path):
    for key in path:
        obj = obj.get(key, MISSING) if isinstance(obj, dict) else MISSING
    return obj


def finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def structure(value, path, types, parents, present):
    """배열 인덱스를 []로 통합해 길이가 다른 배열의 원소 타입을 비교한다."""
    types[path, type(value).__name__] += 1
    if isinstance(value, dict):
        parents[path] += 1
        for key, child in value.items():
            child_path = (*path, key)
            present[child_path] += 1
            structure(child, child_path, types, parents, present)
    elif isinstance(value, list):
        item_path = (*path, "[]")
        if all(type(item) not in (list, dict) for item in value):
            types.update({(item_path, name): count for name, count in
                          Counter(type(item).__name__ for item in value).items()})
        else:
            for item in value:
                structure(item, item_path, types, parents, present)


def transform_ok(matrix):
    """동차 좌표 마지막 행, 회전행 직교성 및 우수 회전(det=+1)을 검사한다."""
    if max(abs(a - b) for a, b in zip(matrix[12:], (0, 0, 0, 1))) > TOLERANCE:
        return False
    rotation = [matrix[i:i + 3] for i in (0, 4, 8)]
    if any(abs(sum(a * b for a, b in zip(row, col)) - (i == j)) > TOLERANCE
           for i, row in enumerate(rotation) for j, col in enumerate(rotation)):
        return False
    (a, b, c), (d, e, f), (g, h, i) = rotation
    return abs(a * (e*i - f*h) - b * (d*i - f*g) + c * (d*h - e*g) - 1) <= TOLERANCE


def extract(data, source, issue, columns=COLUMNS, joints_only=False):
    row = {"source_file": source}
    for name, path in LABELS.items():
        value = field(data, path)
        if isinstance(value, str) and value.strip():
            row[name] = value
        else:
            issue(source, name, "missing" if value is MISSING or value is None else "invalid")

    raw = field(data, ("data_key", "time"))
    if raw is MISSING or raw is None:
        issue(source, "timestamp", "missing")
    else:
        row["timestamp_raw"] = raw if isinstance(raw, str) else compact(raw)
        try:
            timestamp = Decimal(row["timestamp_raw"])
            if not timestamp.is_finite() or not math.isfinite(float(timestamp)):
                raise InvalidOperation
            row["timestamp"] = float(timestamp)
            if timestamp < 0:
                issue(source, "timestamp", "negative", str(timestamp))
        except (InvalidOperation, OverflowError):
            issue(source, "timestamp", "invalid", row["timestamp_raw"])

    for joint in JOINTS:
        value = field(data, ("robot_joint_value", joint))
        if finite(value):
            row[joint] = value
        else:
            issue(source, joint, "missing" if value is MISSING or value is None else "invalid")
    if all(joint in row for joint in JOINTS):
        row["joint_vector"] = compact([float(row[joint]) or 0.0 for joint in JOINTS])

    for name, path in (() if joints_only else MATRICES.items()):
        value = field(data, path)
        if value is MISSING or value is None:
            issue(source, name, "missing")
        elif not isinstance(value, list) or len(value) != 16:
            issue(source, name, "invalid_shape")
        elif any(item is None for item in value):
            issue(source, name, "missing_element")
        elif not all(finite(item) for item in value):
            issue(source, name, "invalid_element")
        else:
            row[name] = compact([float(item) or 0.0 for item in value])
            for axis, index in zip("xyz", (3, 7, 11)):
                row[f"{name}_{axis}"] = value[index]
            if not transform_ok(value):
                issue(source, name, "invalid_transform")
    return tuple(row.get(name) for name in columns)


def write_csv(out, name, header, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def scan(root, out, db, issue, columns, joints_only):
    types, parents, present = Counter(), Counter(), Counter()
    total = 0
    for path in files_in(root):
        total += 1
        source = path.relative_to(root).as_posix()
        try:
            with path.open(encoding="utf-8-sig") as stream:
                data = json.load(stream, object_pairs_hook=read_object)
            if not isinstance(data, dict):
                raise ValueError("root is not an object")
        except (OSError, ValueError) as error:
            issue(source, "$", "read_or_parse_error", str(error))
            continue
        if joints_only:
            # 관절 실습에서는 읽은 객체에서만 변환 필드를 제외한다.
            data.pop("robot_tf", None)
            data.pop("chessboard_tf", None)
        structure(data, (), types, parents, present)
        db.execute(f"INSERT INTO frames VALUES ({','.join('?' for _ in columns)})",
                   extract(data, source, issue, columns, joints_only))
        if total % 5000 == 0:
            print(f"{total:,} JSON 검사 완료", flush=True)
    db.commit()
    if not total:
        raise ValueError(f"JSON 파일이 없습니다: {root}")
    write_csv(out, "schema.csv", ("path", "json_type", "type_count", "missing_from_parent"),
              ((compact(path), kind, count,
                parents[path[:-1]] - present[path] if path and path[-1] != "[]" else "")
               for (path, kind), count in sorted(types.items())))
    return total, types, parents, present


def video_rows(db, issue, gap_writer, gap_hist):
    """디스크에서 정렬하고 한 영상의 프레임만 모아 간격을 계산한다."""
    from itertools import groupby

    rows = db.execute("""
        SELECT video_id, timestamp, timestamp_raw, source_file FROM frames
        WHERE video_id IS NOT NULL ORDER BY video_id, timestamp, source_file
    """)
    for video, group in groupby(rows, key=lambda row: row[0]):
        count = 0
        previous = None
        first = None
        gaps = []
        previous_source = None
        for _, numeric_time, raw, source in group:
            count += 1
            if numeric_time is None:
                continue
            timestamp = Decimal(raw)
            if first is None:
                first = timestamp
            if previous is not None:
                gap = timestamp - previous
                gaps.append(gap)
                gap_writer.writerow((video, previous_source, source, previous, timestamp, gap))
                # 0과 양의 작은 간격은 별개의 구간이다.
                bucket = sum((gap >= 0, gap > 0, gap >= Decimal(".5"), gap >= 1, gap >= 2))
                gap_hist[bucket] += 1
                if not gap:
                    issue(source, "video_id+timestamp", "repeated_timestamp", video)
            previous = timestamp
            previous_source = source
        yield (video, count, len(gaps) + (first is not None), gaps.count(0),
               first, previous, len(gaps), min(gaps, default=None),
               median(gaps) if gaps else None, max(gaps, default=None))


def quartile(db, column, count, fraction):
    position = (count - 1) * fraction
    values = db.execute(f"""SELECT {column} FROM frames WHERE {column} IS NOT NULL
        ORDER BY {column} LIMIT 2 OFFSET ?""", (int(position),))
    lower = next(values)[0]
    upper = next(values, (lower,))[0]
    return lower + (upper - lower) * (position % 1)


def numeric_audit(db, out, issue, fields):
    rows = []
    for column in fields:
        count, low, high = db.execute(
            f"SELECT count({column}), min({column}), max({column}) FROM frames"
        ).fetchone()
        if not count:
            continue
        q1, middle, q3 = (quartile(db, column, count, q) for q in (.25, .5, .75))
        iqr = q3 - q1
        outside = 0
        if iqr > 0:
            for source, value in db.execute(
                f"SELECT source_file, {column} FROM frames WHERE {column} < ? OR {column} > ?",
                (q1 - 1.5 * iqr, q3 + 1.5 * iqr),
            ):
                outside += 1
                issue(source, column, "outside_iqr", value)
        rows.append((column, count, low, q1, middle, q3, high, outside if iqr else None))
    write_csv(out, "numeric_summary.csv",
              ("field", "valid", "min", "q1", "median", "q3", "max", "iqr_flags"), rows)
    return rows


def duplicate_audit(db, out, fields):
    summary = []
    for column in fields:
        query = f"""SELECT {column}, count(*) AS n, min(source_file) FROM frames
                    WHERE {column} IS NOT NULL GROUP BY {column} HAVING n > 1"""
        groups, extra = db.execute(
            f"SELECT count(*), coalesce(sum(n-1), 0) FROM ({query})"
        ).fetchone()
        within = db.execute(f"""SELECT coalesce(sum(n-1), 0) FROM (
            SELECT count(*) AS n FROM frames WHERE video_id IS NOT NULL
            AND {column} IS NOT NULL GROUP BY video_id, {column} HAVING n > 1)""").fetchone()[0]
        summary.append((column, groups, extra, within))
        write_csv(out, f"duplicates_{column}.csv", ("values", "count", "example_file"),
                  db.execute(query + " ORDER BY n DESC"))
    return summary


def plot(out, distributions, frame_counts, gap_hist):
    if any(font.name == "Noto Sans CJK KR" for font in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
    for ax, label in zip(axes.flat, ("product", "behavior", "speed", "trajectory")):
        values = distributions[label][:12]
        ax.barh([name or "(missing)" for name, _ in reversed(values)],
                [count for _, count in reversed(values)])
        ax.set(title=label + (" (top 12)" if len(distributions[label]) > 12 else ""),
               xlabel="Annotated frames")
    ax = axes[1, 1]
    ax.bar(sorted(frame_counts), [frame_counts[n] for n in sorted(frame_counts)])
    ax.set(xlabel="Annotated frames per video", ylabel="Videos")
    ax = axes[1, 2]
    ax.bar(range(len(gap_hist)), gap_hist)
    ax.set_xticks(range(len(gap_hist)), ["<0", "0", "(0,0.5)", "0.5–1", "1–2", "≥2"],
                  rotation=25)
    ax.set(xlabel="Adjacent timestamp gap (raw unit)", ylabel="Pairs")
    fig.savefig(out / "distributions.png", dpi=150)
    plt.close(fig)


def analyze(root, out, db, joints_only=False):
    numeric_fields = JOINTS if joints_only else NUMERIC
    duplicate_fields = ("joint_vector",) if joints_only else DUPLICATES
    columns = (*FRAME_KEYS, *numeric_fields, *duplicate_fields)
    issues = Counter()
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE frames (" + ", ".join(
        f"{name} {'REAL' if name in (*numeric_fields, 'timestamp') else 'TEXT'}" for name in columns
    ) + ")")
    with (out / "issues.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_file", "field", "check", "detail"))

        def issue(source, name, check, detail=""):
            issues[name, check] += 1
            writer.writerow((source, name, check, detail))

        total, types, parents, present = scan(root, out, db, issue, columns, joints_only)
        valid = db.execute("SELECT count(*) FROM frames").fetchone()[0]
        db.execute("CREATE INDEX video_time ON frames(video_id, timestamp, source_file)")
        distributions = {
            name: list(db.execute(f"SELECT {name}, count(*) FROM frames "
                                  f"GROUP BY {name} ORDER BY count(*) DESC, {name}"))
            for name in ("product", "behavior", "speed", "trajectory")
        }
        write_csv(out, "distributions.csv", ("field", "value", "file_count"),
                  ((field, value, count) for field, rows in distributions.items()
                   for value, count in rows))
        write_csv(out, "frames.csv", columns,
                  db.execute("SELECT * FROM frames ORDER BY video_id, timestamp, source_file"))

        stats = Counter()
        frame_counts = Counter()
        gap_hist = [0] * 6
        gap_min = gap_max = None

        # 한 영상씩 처리하면서 CSV를 쓰고 그림에 필요한 집계만 유지한다.
        def summarize_videos(gap_writer):
            nonlocal gap_min, gap_max
            for row in video_rows(db, issue, gap_writer, gap_hist):
                _, count, timed, zero, _, _, pairs, lowest, _, highest = row
                frame_counts[count] += 1
                stats.update(videos=1, timed=timed, frames=count, pairs=pairs, zeros=zero)
                if pairs:
                    gap_min = lowest if gap_min is None else min(gap_min, lowest)
                    gap_max = highest if gap_max is None else max(gap_max, highest)
                yield row

        with (out / "timestamp_gaps.csv").open("w", encoding="utf-8-sig", newline="") as gap_file:
            gap_writer = csv.writer(gap_file)
            gap_writer.writerow(("video_id", "previous_file", "source_file",
                                 "previous_time", "timestamp", "gap"))
            write_csv(out, "videos.csv", ("video_id", "frame_count", "timed_frames",
                      "zero_gaps", "first_time", "last_time", "gap_count", "min_gap",
                      "median_gap", "max_gap"), summarize_videos(gap_writer))

        numeric = numeric_audit(db, out, issue, numeric_fields)
        duplicates = duplicate_audit(db, out, duplicate_fields)
    write_csv(out, "issue_summary.csv", ("field", "check", "count"),
              ((*key, count) for key, count in sorted(issues.items())))
    plot(out, distributions, frame_counts, gap_hist)
    summary = dict(total=total, valid=valid, stats=stats, frame_counts=frame_counts,
                   gap_min=str(gap_min), gap_max=str(gap_max), gap_hist=gap_hist,
                   distributions=distributions, root_schema=sorted(path[-1] for path in present
                                                                   if len(path) == 1),
                   fields_with_missing=sum(parents[path[:-1]] != count
                                           for path, count in present.items()),
                   numeric=numeric, duplicates=duplicates)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--joints-only", action="store_true", help="변환 행렬을 제외한다.")
    args = parser.parse_args()
    root, out = (path.expanduser().resolve() for path in (args.input, args.output))
    if not root.is_dir() or out.is_relative_to(root):
        parser.error("입력은 기존 디렉터리여야 하며 출력은 입력 디렉터리 밖이어야 합니다.")
    # 새 디렉터리에만 쓰므로 기존 산출물과 원본의 파일을 덮어쓰지 않는다.
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / "frames.db")) as db:
        analyze(root, out, db, args.joints_only)


if __name__ == "__main__":
    main()
