import dataclasses
import json
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import os


os.environ["HF_HOME"] = r"C:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"C:\hf_cache\hub"
os.environ["HF_DATASETS_CACHE"] = r"C:\hf_cache\datasets"

@dataclasses.dataclass
class DatasetReport:
    repo_id: str
    fps: float | None
    num_episodes: int | None
    num_frames: int

    image_keys: list
    state_keys: list
    action_keys: list
    non_float_action_keys: list

    image_resolutions: dict
    episode_lengths: dict

    issues: list
    warnings: list

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0


def _safe_get(dataset, idx):
    try:
        return dataset[idx]
    except Exception:
        return None


def check_dataset(
    repo_id: str,
    episodes=None,
    num_samples_to_check: int = 50,
    num_episodes_to_check_frames: int = 5,
    root = r"C:\hf_cache\lerobot",#root="./data/lerobot",
):
    os.environ["HF_HOME"] = root
    issues = []
    warnings = []

    # ---------------------------
    # LOAD LeRobot dataset (only selected episodes)
    # ---------------------------
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        episodes=episodes
    )

    features = dataset.meta.features

    image_keys = sorted(
        k for k, v in features.items()
        if "image" in str(v) or "video" in str(v)
    )

    state_keys = sorted(
        k for k in features
        if k.startswith("observation.state")
    )

    action_keys = sorted(
        k for k in features
        if k.startswith("action")
    )

    non_float_action_keys = [
        k for k in action_keys
        if "float" not in str(features[k])
    ]

    image_resolutions = {}
    for k in image_keys:
        try:
            image_resolutions[k] = getattr(features[k], "shape", None)
        except Exception:
            image_resolutions[k] = None

    if not image_keys:
        issues.append("missing image/video keys")

    if not action_keys:
        issues.append("missing action keys")

    if not state_keys:
        warnings.append("missing state keys")

    if non_float_action_keys:
        warnings.append(f"non-float action keys: {non_float_action_keys}")

    # ---------------------------
    # NaN / Inf check
    # ---------------------------
    nan_keys = set()

    n = min(num_samples_to_check, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    for i in indices:
        sample = _safe_get(dataset, int(i))
        if sample is None:
            continue

        for k in (*state_keys, *action_keys):
            if k not in sample:
                continue

            arr = np.asarray(sample[k])

            if np.issubdtype(arr.dtype, np.floating):
                if not np.isfinite(arr).all():
                    nan_keys.add(k)

    if nan_keys:
        issues.append(f"non-finite values in: {sorted(nan_keys)}")

    # ---------------------------
    # Episode lengths (REAL LeRobot structure)
    # ---------------------------
    episode_lengths = {}

    try:
        epi = dataset.episode_data_index

        from_idx = np.asarray(epi["from"])
        to_idx = np.asarray(epi["to"])

        lengths = (to_idx - from_idx).astype(int)

        episode_lengths = {
            int(i): int(l)
            for i, l in enumerate(lengths)
        }

        q1 = np.percentile(lengths, 25)
        q3 = np.percentile(lengths, 75)
        iqr = q3 - q1

        episode_lengths["_summary"] = {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "iqr": float(iqr),
        }

        short = np.where(lengths < max(5, q1 - 1.5 * iqr))[0]

        if len(short) > 0:
            warnings.append(
                f"short episodes detected: {len(short)} examples={short[:10].tolist()}"
            )

    except Exception as e:
        warnings.append(f"episode analysis failed: {e}")

    # ---------------------------
    # FPS check
    # ---------------------------
    fps = None

    try:
        if len(dataset) > 10 and "timestamp" in dataset[0]:

            fps_estimates = []
            step = max(1, len(dataset) // 20)

            for start in range(0, len(dataset) - 50, step):

                ts = []
                for i in range(start, start + 50):
                    sample = _safe_get(dataset, i)
                    if sample and "timestamp" in sample:
                        ts.append(float(sample["timestamp"]))

                ts = np.asarray(ts)

                if len(ts) > 2:
                    dt = np.diff(ts)
                    if np.all(dt > 0):
                        fps_estimates.append(1.0 / np.mean(dt))

            if fps_estimates:
                fps = float(np.median(fps_estimates))

    except Exception as e:
        warnings.append(f"fps check failed: {e}")
    if episodes is not None:
        num_episodes = len(episodes)
    else:
        episode_ids = np.asarray(dataset["episode_index"])
        num_episodes = len(np.unique(episode_ids))
    return DatasetReport(
        repo_id=repo_id,
        fps=fps,
        num_episodes = num_episodes,
        num_frames=len(dataset),

        image_keys=image_keys,
        state_keys=state_keys,
        action_keys=action_keys,
        non_float_action_keys=non_float_action_keys,

        image_resolutions=image_resolutions,
        episode_lengths=episode_lengths,

        issues=issues,
        warnings=warnings,
    )


def print_report(report: DatasetReport):
    status = "PASS" if report.is_valid else "FAIL"

    print(f"\nDataset report: {report.repo_id}")
    print(f"Status: {status}")
    print(f"fps: {report.fps}")
    print(f"episodes: {report.num_episodes}")
    print(f"frames: {report.num_frames}")

    print(f"image keys: {report.image_keys}")
    print(f"state keys: {report.state_keys}")
    print(f"action keys: {report.action_keys}")

    if report.episode_lengths:
        print(f"episode summary: {report.episode_lengths.get('_summary')}")

    if report.issues:
        print("\nIssues:")
        for i in report.issues:
            print(f"- {i}")

    if report.warnings:
        print("\nWarnings:")
        for w in report.warnings:
            print(f"- {w}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    episodes = [5,6,7]
    parser.add_argument(
        "repo_id",
        nargs="?",
        default="lerobot/droid_1.0.1"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        default= episodes, # None
        help="List of episodes to load, e.g. --episodes 0 2 4"
    )

    args = parser.parse_args()

    report = check_dataset(
        repo_id=args.repo_id,
        episodes=args.episodes
    )

    print_report(report)

    with open("report.json", "w") as f:
        json.dump(dataclasses.asdict(report), f, indent=2, default=str)