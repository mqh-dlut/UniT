"""Rebuild and replace the two TacVerse cache_copy1 directories from original JPEGs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
from zoneinfo import ZoneInfo

import cv2
from hydra.utils import instantiate
from numcodecs import blosc
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
import zarr

from UniT.dataset import dual_branch_preprocess_frozen as preprocess
from UniT.utils.hydra_compat import migrate_legacy_targets


PROJECT = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/mmm/recur_UniT")
CROP_SOURCE = "https://github.com/raghavauppuluri13/gsmini/blob/main/gsmini/gsdevice.py#L44-L57"
IMAGE_KEYS = ("image", "surface_image", "marker_image")
SPECS = (
    ("tacverse_force_regression", "ForceRegression", "split_manifest.csv",
     "data/outputs/clf_force_fair_20261126/force_dual_new_copy2_seed42/.hydra/config.yaml", (3835, 1279, 1278)),
    ("tacverse_shape_gelsightmarker", "Classification", "manifest.csv",
     "data/outputs/clf_force_fair_20261126/clf_dual_new_copy3_seed42/.hydra/config.yaml", (2476, 618)),
)


@dataclass
class DatasetPlan:
    target: Path
    raw_store: Path
    jpeg_root: Path
    rows: list
    jpeg_paths: list
    config: Path
    split_counts: tuple
    manifest: dict
    files: tuple

    @property
    def old_cache(self):
        return self.target / "cache_copy1"

    @property
    def label_key(self):
        return "force" if len(self.split_counts) == 3 else "label"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def load_array(cache, key, mode="r"):
    return np.load(cache / f"{key}.npy", mmap_mode=mode, allow_pickle=False)


def plan_dataset(name, task, csv_name, config_path, split_counts):
    source = ROOT / name
    raw_store = source / "replay_buffer.zarr"
    target = ROOT / f"{name}_dual"
    old_cache = target / "cache_copy1"
    require(not target.is_symlink() and not old_cache.is_symlink()
            and list(target.iterdir()) == [old_cache], f"Unexpected cache layout: {target}")
    files = tuple(sorted(old_cache.iterdir()))
    require(all(p.is_file() and not p.is_symlink() for p in files),
            f"Unexpected symlink or subdirectory in {old_cache}")
    manifest = read_json(old_cache / "manifest.json")
    parameters = manifest["dataset_parameters"]
    require("official_crop" not in manifest, f"Official crop already published: {target}")
    require(Path(parameters["source_path"]).resolve() == raw_store.resolve(), target)
    require(parameters["image_shape"] == [128, 160]
            and parameters["second_branch_mode"] == "binary_marker", parameters)
    digest = hashlib.sha256(Path(preprocess.__file__).read_bytes()).hexdigest()
    require(manifest["preprocess_sha256"] == digest and manifest["verification"]["exact_equal"],
            f"Original preprocessing provenance mismatch: {target}")

    jpeg_root = (ROOT / "TacVerse" / task / "GelsightMarker").resolve()
    manifest_csv = source / csv_name
    if task == "ForceRegression":
        require(Path(read_json(source / "dataset_metadata.json")["source_directory"]).resolve()
                == jpeg_root, f"Force JPEG directory disagrees with the original conversion metadata: {jpeg_root}")
    else:
        for path, key in ((manifest_csv, "source_manifest_sha256"),
                          (source / "class_mapping.json", "class_mapping_sha256")):
            require(hashlib.sha256(path.read_bytes()).hexdigest() == manifest[key],
                    f"Classification source metadata changed: {path}")
    with manifest_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    count = sum(split_counts)
    require(len(rows) == manifest["total_samples"] == count, f"Sample count mismatch: {target}")
    config = PROJECT / config_path
    jpeg_paths = []
    missing = []
    for i, row in enumerate(rows):
        require(int(row["global_index"]) == i, f"Unexpected manifest order at {manifest_csv}:{i}")
        path = (jpeg_root / row["source_relative_path"]).resolve()
        require(jpeg_root in path.parents and path.suffix.lower() in {".jpg", ".jpeg"}, path)
        if not path.is_file():
            missing.append(str(path))
        jpeg_paths.append(path)
    if missing:
        raise FileNotFoundError(
            f"{target.name}: {len(missing)}/{count} original JPEGs missing under {jpeg_root}. "
            f"Examples: {missing[:5]}. No Zarr image fallback; cannot rebuild this dataset."
        )
    require(len(set(jpeg_paths)) == count, f"Repeated JPEG paths: {manifest_csv}")
    return DatasetPlan(target, raw_store, jpeg_root, rows, jpeg_paths, config,
                       split_counts, manifest, files)


def verify_source_metadata(plan):
    cache = plan.old_cache
    root = zarr.open_group(str(plan.raw_store), mode="r")
    data = root["data"]
    count = len(plan.rows)
    require(data["image"].shape == (count, 240, 320, 3)
            and data["image"].dtype == np.uint8, f"Unexpected raw Zarr layout: {plan.raw_store}")
    split_keys = ("train_indices", "val_indices", "test_indices")[:len(plan.split_counts)]
    index_arrays = [load_array(cache, key) for key in split_keys]
    require(tuple(map(len, index_arrays)) == plan.split_counts, f"Split counts differ: {cache}")
    np.testing.assert_array_equal(np.sort(np.concatenate(index_arrays)), np.arange(count))
    split = np.empty(count, dtype=np.int8)
    for i, indices in enumerate(index_arrays):
        split[indices] = i
    ends = root["meta/episode_ends"][:]
    labels = data[plan.label_key][:]
    original_metadata = dict(
        global_index=np.arange(count), split=split, episode_ends=ends,
        storage_group_index=np.searchsorted(ends, np.arange(count), side="right"),
    )
    original_metadata[plan.label_key] = labels
    if plan.label_key == "force":
        sample_ids = np.array([int(row["sample_id"]) for row in plan.rows], dtype=np.int64)
        np.testing.assert_array_equal(data["sample_id"][:], sample_ids)
        np.testing.assert_array_equal(data["split"][:], split)
        np.testing.assert_array_equal(np.array(("train", "val", "test"))[split],
                                      [row["split"] for row in plan.rows])
        np.testing.assert_array_equal(labels, np.array(
            [[float(row[axis]) for axis in ("fx", "fy", "fz")] for row in plan.rows], dtype=np.float32))
        original_metadata["sample_id"] = sample_ids
    else:
        mapping = read_json(cache / "class_mapping.json")
        require(mapping["num_classes"] == 9 and np.unique(labels).size == 9, "Expected 9 classes")
        for row, label in zip(plan.rows, labels):
            require(int(row["label"]) == mapping["class_to_label"][row["class_name"]] == label, row)
    for key, expected in original_metadata.items():
        actual = load_array(cache, key)
        require(actual.dtype == expected.dtype, f"{cache}/{key}: dtype mismatch")
        np.testing.assert_array_equal(actual, expected, err_msg=f"{cache}/{key}")


def decode_jpeg(plan, i):
    path = plan.jpeg_paths[i]
    raw = path.read_bytes()
    expected_digest = plan.rows[i].get("source_sha256")
    if expected_digest:
        require(hashlib.sha256(raw).hexdigest() == expected_digest, f"JPEG checksum changed: {path}")
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape[0] > 240 and bgr.shape[1] > 320,
            f"Missing, corrupt or already reduced JPEG: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_borders(height, width):
    return int(height * (1 / 7)), int(np.floor(width * (1 / 7)))


def resize_crop_mini(rgb):
    """The gsmini resize_crop_mini crop and INTER_AREA resize, in RGB."""
    height, width = rgb.shape[:2]
    rows, cols = crop_borders(height, width)
    return cv2.resize(rgb[rows:height - rows, cols:width - cols, :], (320, 240),
                      interpolation=cv2.INTER_AREA)


def process(plan, cropped, return_debug=False):
    parameters = plan.manifest["dataset_parameters"]
    return preprocess.preprocess_dual_branch(
        cropped, resized_image_shape=parameters["image_shape"],
        second_branch_mode=parameters["second_branch_mode"], return_debug=return_debug,
    )


def marker_diameters(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return np.sqrt(stats[1:, cv2.CC_STAT_AREA] * 4 / np.pi)


def preview_samples(plans, output):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    output.mkdir(parents=True, exist_ok=True)
    allen_store = zarr.open_group(str(ROOT / "allen_key_gelsight" / "replay_buffer.zarr"), mode="r")
    allen = allen_store["data/tactile_image"]
    allen_diameter = np.median(np.concatenate([
        marker_diameters(preprocess.preprocess_rgb(allen[i])["contour_mask"])
        for i in (0, len(allen) // 2, len(allen) - 1)
    ]))
    print(f"Allen Key reference: median equivalent Marker diameter {allen_diameter:.2f} px at 240x320")
    for plan in plans:
        fig, axes = plt.subplots(3, 4, figsize=(12, 7.6), layout="constrained")
        diameters = [[], []]
        for axs, i in zip(axes, (0, len(plan.rows) // 2, len(plan.rows) - 1)):
            rgb = decode_jpeg(plan, i)
            cropped = resize_crop_mini(rgb)
            branches, debug = process(plan, cropped, return_debug=True)
            uncropped = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
            diameters[0].extend(marker_diameters(preprocess.preprocess_rgb(uncropped)["contour_mask"]))
            diameters[1].extend(marker_diameters(debug["contour_mask"]))
            require(np.any(branches["marker_image"]) and np.any(debug["repair_mask"])
                    and not np.array_equal(debug["surface_rgb"], cropped),
                    f"Sample check: no Marker or Surface repair for {plan.jpeg_paths[i]}")
            axs[0].imshow(rgb)
            height, width = rgb.shape[:2]
            rows, cols = crop_borders(height, width)
            axs[0].add_patch(Rectangle((cols, rows), width - 2 * cols, height - 2 * rows,
                                       fill=False, color="white", linestyle="--", linewidth=1))
            axs[1].imshow(cropped)
            axs[2].imshow(branches["surface_image"])
            axs[3].imshow(branches["marker_image"][..., 0], cmap="gray", vmin=0, vmax=1)
            axs[0].set_xlabel(f"Global index {i} | {plan.jpeg_paths[i].stem}", fontsize=8)
            for ax in axs:
                ax.set_xticks([])
                ax.set_yticks([])
        for ax, name in zip(axes[0], ("Original JPEG / crop box", "Official crop 240×320",
                                      "Surface 128×160", "Marker 128×160")):
            ax.set_title(name)
        path = output / f"{plan.target.name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        before, after = (float(np.median(values)) for values in diameters)
        print(f"{plan.target.name}: sample Marker diameter {before:.2f} -> {after:.2f} px; {path}")


def ensure_unused(plans):
    paths = [p for plan in plans for p in (plan.target, plan.old_cache, *plan.files)]
    result = subprocess.run(["lsof", "-w", "-nP", "-Fpcn", "--", *map(str, paths)],
                            capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1) or result.stderr:
        raise RuntimeError(f"Could not check open cache files: {result.stderr.strip()}")
    if result.stdout:
        raise RuntimeError(f"Cache files or directories currently in use:\n{result.stdout}")


def open_worker(plan, cache):
    global worker_plan, worker_raw, worker_arrays
    cv2.setNumThreads(1)
    blosc.set_nthreads(1)
    worker_plan = plan
    worker_raw = zarr.open_group(str(plan.raw_store), mode="r")["data/image"]
    worker_arrays = {key: load_array(cache, key, "r+") for key in IMAGE_KEYS}


def regenerate_block(bounds):
    begin, end = bounds
    raw_shapes = Counter()
    old_rgb = worker_raw[begin:end]
    for i, historical in enumerate(old_rgb, begin):
        rgb = decode_jpeg(worker_plan, i)
        raw_shapes[rgb.shape[:2]] += 1
        # Confirm the JPEG, channel order and row match the historical conversion.
        legacy_rgb = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
        require(np.array_equal(legacy_rgb, historical),
                f"JPEG does not match its original Zarr row {i}: {worker_plan.jpeg_paths[i]}")
        cropped = resize_crop_mini(rgb)
        require(np.any(cropped), f"Empty cropped image at {worker_plan.jpeg_paths[i]}")
        branches = process(worker_plan, cropped)
        for key, array in worker_arrays.items():
            require(branches[key].shape == array.shape[1:] and branches[key].dtype == array.dtype,
                    f"Invalid output for row {i}, {key}")
            array[i] = branches[key]
    return end - begin, raw_shapes


def verify_arrays(plan, cache):
    require({p.name for p in cache.iterdir()} | {"manifest.json"} == {p.name for p in plan.files},
            f"Cache filenames differ: {cache}")
    for old in plan.files:
        if old.name not in {"manifest.json", *(f"{key}.npy" for key in IMAGE_KEYS)}:
            require(old.read_bytes() == (cache / old.name).read_bytes(), f"Metadata changed: {old.name}")
    count = len(plan.rows)
    changed_rgb = 0
    zero_marker = 0
    ranges = {}
    for key in IMAGE_KEYS:
        old, new = load_array(plan.old_cache, key), load_array(cache, key)
        channels = 1 if key == "marker_image" else 3
        require(old.shape == new.shape == (count, 128, 160, channels)
                and old.dtype == new.dtype == np.float32
                and old.flags.c_contiguous and new.flags.c_contiguous, f"Array schema mismatch: {key}")
        min_value, max_value = 1.0, 0.0
        for begin in range(0, count, 64):
            batch = new[begin:begin + 64]
            require(np.isfinite(batch).all(), f"Nonfinite values in {key} at {begin}")
            min_value = min(min_value, float(batch.min()))
            max_value = max(max_value, float(batch.max()))
            nonempty = np.any(batch, axis=(1, 2, 3))
            if key == "marker_image":
                require(((batch == 0) | (batch == 1)).all(), f"Nonbinary Marker at {begin}")
                zero_marker += int((~nonempty).sum())
            else:
                require(nonempty.all(), f"Empty {key} at {begin}")
            if key == "image":
                changed_rgb += int(np.any(old[begin:begin + len(batch)] != batch, axis=(1, 2, 3)).sum())
        require(0 <= min_value <= max_value <= 1, f"Values outside [0,1] in {key}")
        ranges[key] = [min_value, max_value]

    checked = {}
    for split in ("train", "val", "test")[:len(plan.split_counts)]:
        ids = load_array(cache, f"{split}_indices")
        checked[split] = []
        for position in (0, len(ids) // 2, len(ids) - 1):
            idx = int(ids[position])
            reference = process(plan, resize_crop_mini(decode_jpeg(plan, idx)))
            for key in IMAGE_KEYS:
                np.testing.assert_array_equal(load_array(cache, key)[idx], reference[key],
                                              err_msg=f"{plan.target.name}: {split} row {idx}, {key}")
            checked[split].append(dict(dataset_index=position, global_index=idx))
    return checked, dict(changed_rgb_rows=changed_rgb, zero_marker_rows=zero_marker, ranges=ranges)


def verify_readers(plan, cache):
    config = migrate_legacy_targets(OmegaConf.load(plan.config)).task.dataset
    require(Path(config.cache_path) == plan.old_cache, f"YAML cache path mismatch: {plan.config}")
    dataset = instantiate(config, cache_path=str(cache))
    splits = [dataset, dataset.get_validation_dataset()]
    if plan.label_key == "force":
        splits.append(dataset.get_test_dataset())
    require(tuple(map(len, splits)) == plan.split_counts, f"Dataset split lengths differ: {cache}")
    for split in splits:
        batch = next(iter(DataLoader(split, batch_size=2, num_workers=0, shuffle=False)))
        indices = split.indices[:2]
        require(set(batch) == {*IMAGE_KEYS, plan.label_key}, f"Dataset keys differ: {cache}")
        for key, tensor in batch.items():
            np.testing.assert_array_equal(tensor.numpy(), load_array(cache, key)[indices],
                                          err_msg=f"DataLoader mismatch: {cache}/{key}")
    print(f"Dataset/DataLoader OK: {cache}; split counts {plan.split_counts}")


def generate(plan, staging, workers):
    dest = staging / plan.target.name
    cache = dest / "cache_copy1"
    cache.mkdir(parents=True)
    shutil.copymode(plan.target, dest)
    shutil.copymode(plan.old_cache, cache)
    for path in plan.files:
        if path.name == "manifest.json":
            continue
        if path.stem in IMAGE_KEYS and path.suffix == ".npy":
            old = load_array(plan.old_cache, path.stem)
            output = np.lib.format.open_memmap(cache / path.name, mode="w+",
                                               dtype=old.dtype, shape=old.shape)
            del output, old
            shutil.copymode(path, cache / path.name)
        else:
            shutil.copy2(path, cache / path.name)
    count = len(plan.rows)
    raw_shapes = Counter()
    block = 18  # Two image chunks in the original Zarr.
    bounds = [(i, min(i + block, count)) for i in range(0, count, block)]
    print(f"Generating {count} rows: {cache} ({workers} workers)")
    completed = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=open_worker, initargs=(plan, cache)) as pool:
        for size, shapes in pool.map(regenerate_block, bounds):
            completed += size
            raw_shapes.update(shapes)
            if completed % (block * 25) == 0 or completed == count:
                print(f"{plan.target.name}: {completed}/{count}")
    require(completed == count, f"Incomplete cache: {cache}")
    for key in IMAGE_KEYS:
        with (cache / f"{key}.npy").open("r+b") as stream:
            os.fsync(stream.fileno())
    checked, summary = verify_arrays(plan, cache)
    print(f"{plan.target.name}: {summary}")
    manifest = dict(plan.manifest)
    manifest["verification"] = dict(exact_equal=True, max_absolute_difference=0.0,
                                    reference="Original JPEG with official crop, then frozen preprocessing",
                                    checked=checked)
    manifest["official_crop"] = dict(
        source=CROP_SOURCE, jpeg_directory=str(plan.jpeg_root), output_shape=[240, 320, 3],
        original_jpeg_shapes={f"{h}x{w}": n for (h, w), n in sorted(raw_shapes.items())},
        legacy_zarr_rows_verified=count, **summary,
    )
    with (cache / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    shutil.copymode(plan.old_cache / "manifest.json", cache / "manifest.json")
    verify_readers(plan, cache)


def exchange_directories(first, second):
    # Linux renameat2(RENAME_EXCHANGE) keeps the configured path present throughout publication.
    renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    if renameat2(-100, os.fsencode(first), -100, os.fsencode(second), 2) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), f"{first} <-> {second}")


def publish(plans, staging):
    ensure_unused(plans)
    prepared, swapped = [], []
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    # Defer interrupts during the directory exchanges and possible rollback.
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    try:
        for plan in plans:
            candidate = staging / plan.target.name
            backup = ROOT / f"{plan.target.name}.backup_before_official_crop_{stamp}"
            require(not backup.exists() and not backup.is_symlink(), f"Backup already exists: {backup}")
            candidate.rename(backup)
            prepared.append((candidate, backup))
        for plan, (_, backup) in zip(plans, prepared):
            exchange_directories(plan.target, backup)
            swapped.append((plan.target, backup))
        for plan in plans:
            verify_readers(plan, plan.old_cache)
    except BaseException:
        for target, backup in reversed(swapped):
            exchange_directories(target, backup)
        for candidate, backup in prepared:
            backup.rename(candidate)
        raise
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    for target, backup in swapped:
        print(f"PUBLISHED {target}\nBACKUP {backup}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    require(args.workers > 0, "Worker count must be positive")
    cv2.setNumThreads(1)
    blosc.set_nthreads(1)
    plans = [plan_dataset(*spec) for spec in SPECS]
    for plan in plans:
        verify_source_metadata(plan)
    preview_samples(plans, args.preview_dir.resolve())
    if args.preview_only:
        return
    lock = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY)
    staging = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_unused(plans)
        required = sum(path.stat().st_size for plan in plans for path in plan.files)
        free = shutil.disk_usage(ROOT).free
        require(free > required, f"Insufficient staging space: need {required} bytes, have {free}")
        print(f"Preflight: {free:,} bytes free; new caches need approximately {required:,} bytes")
        for plan in plans:
            verify_readers(plan, plan.old_cache)
        staging = Path(tempfile.mkdtemp(prefix=".tacverse_official_crop_", dir=ROOT))
        print(f"Staging: {staging}")
        for plan in plans:
            generate(plan, staging, args.workers)
        publish(plans, staging)
        staging.rmdir()
    except BaseException:
        if staging is not None:
            print(f"Staging retained for inspection: {staging}")
        raise
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
