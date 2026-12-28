#!/usr/bin/env python3
"""合并 hybrid_reading 数据集的 train、val 和 test 分割。

默认在数据集根目录下创建 ``all`` 分割：

    images/all/
    detect_labels/all/
    segment_labels/all/
    all_draft_values.csv

用法示例：

    python scripts/merge_hybrid_reading.py \
        --data-dir /home/zby/data/hybrid_reading

合并后可直接使用整个数据集评估：

    python scripts/evaluate_draftformer.py ... \
        --data-dir /home/zby/data/hybrid_reading \
        --split all
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


SPLITS = ("train", "val", "test")
DATA_SUBDIRS = ("images", "detect_labels", "segment_labels")
MERGED_SPLIT = "all"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 hybrid_reading 数据集分割")
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="包含 images、detect_labels、segment_labels 和各 split CSV 的数据集根目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出数据集根目录，默认与 --data-dir 相同",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="替换输出目录中已有的 all 分割及 all_draft_values.csv",
    )
    return parser.parse_args()


def _source_files(root: Path, subdir: str, split: str) -> list[Path]:
    directory = root / subdir / split
    if not directory.is_dir():
        raise FileNotFoundError(f"找不到数据目录: {directory}")
    return sorted(path for path in directory.iterdir() if path.is_file())


def _check_duplicate_names(files_by_split: dict[str, list[Path]], description: str) -> None:
    seen: dict[str, str] = {}
    for split, files in files_by_split.items():
        for path in files:
            name = path.name
            previous_split = seen.get(name)
            if previous_split is not None:
                raise ValueError(
                    f"{description}存在重复文件名 {name!r}: {previous_split} 和 {split}"
                )
            seen[name] = split


def _merge_files(data_dir: Path, output_dir: Path) -> int:
    copied = 0
    for subdir in DATA_SUBDIRS:
        files_by_split = {
            split: _source_files(data_dir, subdir, split) for split in SPLITS
        }
        _check_duplicate_names(files_by_split, f"{subdir} ")

        target_dir = output_dir / subdir / MERGED_SPLIT
        target_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            for source in files_by_split[split]:
                shutil.copy2(source, target_dir / source.name)
                copied += 1
    return copied


def _merge_csvs(data_dir: Path, output_dir: Path) -> tuple[int, list[str]]:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    seen_filenames: dict[str, str] = {}

    for split in SPLITS:
        csv_path = data_dir / f"{split}_draft_values.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"找不到深度标注 CSV: {csv_path}")

        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "filename" not in reader.fieldnames:
                raise ValueError(f"CSV 缺少 filename 列: {csv_path}")
            for field in reader.fieldnames:
                if field not in fieldnames:
                    fieldnames.append(field)

            for row_number, row in enumerate(reader, start=2):
                filename = (row.get("filename") or "").strip()
                if not filename:
                    raise ValueError(f"CSV 第 {row_number} 行 filename 为空: {csv_path}")
                previous_split = seen_filenames.get(filename)
                if previous_split is not None:
                    raise ValueError(
                        f"深度标注存在重复 filename {filename!r}: "
                        f"{previous_split} 和 {split}"
                    )
                seen_filenames[filename] = split
                rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"{MERGED_SPLIT}_draft_values.csv"
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), fieldnames


def _prepare_output(output_dir: Path, force: bool) -> None:
    existing = [
        output_dir / subdir / MERGED_SPLIT for subdir in DATA_SUBDIRS
    ] + [output_dir / f"{MERGED_SPLIT}_draft_values.csv"]
    existing = [path for path in existing if path.exists()]
    if existing and not force:
        paths = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "合并目标已存在；如需替换，请显式指定 --force:\n" + paths
        )
    if force:
        for path in existing:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = (args.output_dir or args.data_dir).expanduser().resolve()

    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据集根目录不存在: {data_dir}")

    _prepare_output(output_dir, args.force)
    copied = _merge_files(data_dir, output_dir)
    csv_rows, fieldnames = _merge_csvs(data_dir, output_dir)

    print(f"已合并 {copied} 个文件到: {output_dir}")
    print(f"已合并 {csv_rows} 条深度标注到: {output_dir / 'all_draft_values.csv'}")
    print(f"CSV 字段: {', '.join(fieldnames)}")


if __name__ == "__main__":
    main()
