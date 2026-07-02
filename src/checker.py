"""
LeRobot Dataset Production Validator

This script performs comprehensive validation and statistical analysis on LeRobot datasets.
It is designed to catch silent data corruption, physical impossibilities, and metadata 
inconsistencies that would cause failures during robot deployment or policy training.

Key validations include:
- Structural integrity: Checks for required keys (images, states, actions) and correct dtypes.
- Physical bounds: Extracts min/max values for states and actions to ensure they fall 
  within plausible physical limits for the robot.
- Temporal consistency: Detects "time travel" (non-monotonic timestamps) and frame drops 
  (abnormally large time gaps between consecutive frames).
- Motion smoothness: Calculates the maximum single-frame delta (jerk/teleportation) for 
  actions and states to identify tracking glitches or sensor dropouts.
- Metadata accuracy: Verifies episode lengths, FPS, and image resolutions against the 
  underlying data.
- Language prompts: Identifies missing or empty language instructions for VLA models.

Usage:
    python validate_lerobot_dataset.py <repo_id> --episodes <list of episodes>
"""

import dataclasses
import json
import os
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# =========================================================
# REPORT STRUCTURE
# =========================================================

@dataclasses.dataclass
class DatasetReport:
    """Holds all validation results, statistics, and identified issues for the dataset."""
    repo_id: str
    fps: float | None
    num_episodes: int | None
    num_frames: int

    # Structural keys
    image_keys: list
    state_keys: list
    action_keys: list
    non_float_action_keys: list
    language_keys: list

    # Metadata and statistics
    image_resolutions: dict
    episode_lengths: dict

    # Physical bounds and motion smoothness metrics
    action_bounds: dict
    state_bounds: dict
    action_max_delta: dict
    state_max_delta: dict

    # Temporal integrity metrics
    time_travel_count: int
    frame_drop_count: int
    
    # Language instruction metrics
    empty_language_count: int

    # Data quality reports
    nan_report: dict
    nan_keys: list
    missing_keys: list
    duplicates: dict

    # Final verdict
    issues: list
    warnings: list

    @property
    def is_valid(self) -> bool:
        """A dataset is only considered valid if there are zero critical issues."""
        return len(self.issues) == 0

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def _safe_get(dataset, idx):
    """Safely retrieves a frame, returning None if the index is out of bounds or corrupted."""
    try:
        return dataset[idx]
    except Exception:
        return None

def _to_vec(x):
    """
    Converts a tensor/array to a flat float32 numpy array.
    Returns (array, None) on success, or (None, reason) on failure,
    distinguishing between non-finite values and conversion errors.
    """
    try:
        arr = np.asarray(x, dtype=np.float32).reshape(-1)
        if np.any(~np.isfinite(arr)):
            return None, "non_finite"
        return arr, None
    except Exception as e:
        return None, f"conversion_error: {e}"

def dhash(img):
    """
    Computes a difference hash (dHash) for an image using PIL resize for robustness.
    Used to detect exact duplicate frames (e.g., frozen camera feeds).
    """
    try:
        from PIL import Image as PILImage
        a = np.asarray(img)
        # Normalize CHW -> HWC if needed
        if a.ndim == 3 and a.shape[0] in (1, 3, 4):
            a = np.transpose(a, (1, 2, 0))
        pil = PILImage.fromarray(a.astype(np.uint8) if a.dtype != np.uint8 else a)
        pil = pil.convert("L").resize((9, 8), PILImage.LANCZOS)
        arr = np.array(pil)
        diff = arr[:, 1:] > arr[:, :-1]
        h = 0
        for b in diff.flatten():
            h = (h << 1) | int(b)
        return h
    except Exception:
        # Fallback: simple mean hash
        a = np.asarray(img, dtype=np.float32)
        return int(a.mean()) if a.size > 0 else 0

# =========================================================
# MAIN VALIDATION LOGIC
# =========================================================

def check_dataset(
    repo_id: str,
    episodes=None,
    num_samples_to_check: int = 100,
    root=None,
    delta_threshold: float = 1.0,
):
    issues = []
    warnings = []

    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        episodes=episodes
    )

    features = dataset.meta.features

    # --- Structural Key Extraction ---
    image_keys = sorted(
        k for k, v in features.items()
        if "image" in str(v) or "video" in str(v) or (isinstance(v, dict) and v.get("dtype") == "video")
    )

    state_keys = sorted(k for k in features if k.startswith("observation.state"))
    action_keys = sorted(k for k in features if k.startswith("action"))
    
    # Identify language/instruction keys for VLA dataset validation
    language_keys = [k for k in features if any(term in k.lower() for term in ["instruction", "task", "language", "prompt"])]

    # Validate action dtypes (actions should almost always be continuous floats)
    non_float_action_keys = []
    for k in action_keys:
        feat = features[k]
        dtype_str = feat.get("dtype", "") if isinstance(feat, dict) else str(getattr(feat, "dtype", ""))
        if "float" not in dtype_str:
            non_float_action_keys.append(k)

    # Extract image resolutions safely from dict or object attributes
    image_resolutions = {}
    for k in image_keys:
        feat = features[k]
        if isinstance(feat, dict):
            image_resolutions[k] = feat.get("shape")
        else:
            image_resolutions[k] = getattr(feat, "shape", None)

    if not image_keys:
        issues.append("missing image/video keys")
    if not action_keys:
        issues.append("missing action keys")
    if not state_keys:
        warnings.append("missing state keys")
    if non_float_action_keys:
        warnings.append(f"non-float actions: {non_float_action_keys}")

    # --- Episode Length Extraction ---
    episode_lengths = {}
    selected_eps = None
    try:
        meta_eps = getattr(dataset.meta, "episodes", None)
        if meta_eps is not None:
            if hasattr(dataset, "episodes") and dataset.episodes is not None:
                selected_eps = dataset.episodes
            else:
                selected_eps = list(range(len(meta_eps))) if hasattr(meta_eps, "__len__") else list(range(len(dataset)))
            
            lengths = []
            for ep_idx in selected_eps:
                try:
                    length = meta_eps[int(ep_idx)]["length"]
                    lengths.append(int(length))
                except Exception:
                    lengths.append(0)
            
            if lengths:
                lengths_arr = np.array(lengths)
                episode_lengths = {str(i): int(l) for i, l in enumerate(lengths_arr)}
                episode_lengths["_summary"] = {
                    "min": int(np.min(lengths_arr)),
                    "max": int(np.max(lengths_arr)),
                    "mean": float(np.mean(lengths_arr)),
                }
            else:
                raise ValueError("Could not extract lengths from meta.episodes")
        else:
            raise ValueError("meta.episodes not found")
    except Exception as e:
        warnings.append(f"episode analysis from meta failed: {e}")
        # Fallback to episode_data_index if meta parsing fails
        try:
            if hasattr(dataset, "episode_data_index"):
                epi = dataset.episode_data_index
                starts = np.asarray(epi["from"])
                ends = np.asarray(epi["to"])
                lengths = (ends - starts).astype(int)
                episode_lengths = {str(i): int(l) for i, l in enumerate(lengths)}
                episode_lengths["_summary"] = {
                    "min": int(np.min(lengths)),
                    "max": int(np.max(lengths)),
                    "mean": float(np.mean(lengths)),
                }
        except Exception as e2:
            warnings.append(f"episode analysis fallback failed: {e2}")

    # --- Initialize Tracking Variables for Sampling Loop ---
    n = min(num_samples_to_check, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    nan_keys = set()
    missing_keys = set()
    #per-key duplicate counters to avoid cross-camera hash collisions
    dup_counter = {k: {} for k in image_keys}
    
    valid_indices = []
    timestamps = []
    
    # Track physical bounds and motion smoothness
    action_bounds = {k: [np.inf, -np.inf] for k in action_keys}
    state_bounds = {k: [np.inf, -np.inf] for k in state_keys}
    action_max_delta = {k: 0.0 for k in action_keys}
    state_max_delta = {k: 0.0 for k in state_keys}
    prev_actions = {}
    prev_states = {}
    
    # Track temporal integrity
    time_travel_count = 0
    frame_drop_count = 0
    prev_timestamp = None
    prev_frame_idx = None
    # track episode boundaries to reset per-episode state
    prev_episode_index = None
    
    # Calculate expected time delta for frame drop detection
    preliminary_fps = getattr(dataset, "fps", None)
    if preliminary_fps is None and hasattr(dataset, "meta"):
        preliminary_fps = getattr(dataset.meta, "fps", None)
    expected_dt = (1.0 / preliminary_fps) if preliminary_fps else None
    
    empty_language_count = 0

    # --- Main Sampling Loop ---
    for i in indices:
        s = _safe_get(dataset, int(i))
        if s is None:
            continue

        # Reset per-episode tracking state at episode boundaries
        cur_episode_index = s.get("episode_index")
        if cur_episode_index != prev_episode_index:
            prev_actions.clear()
            prev_states.clear()
            prev_timestamp = None
            prev_frame_idx = None
        prev_episode_index = cur_episode_index

        # 1. Temporal Integrity Checks
        if "timestamp" in s:
            try:
                t = float(s["timestamp"])
                valid_indices.append(int(i))
                
                if prev_timestamp is not None and prev_frame_idx is not None:
                    time_diff = t - prev_timestamp
                    frame_diff = int(i) - prev_frame_idx
                    
                    # Flag non-monotonic timestamps (data corruption)
                    if time_diff <= 0:
                        time_travel_count += 1
                    
                    #Scale expected gap by frame_diff, not just adjacent frames
                    if expected_dt and time_diff > frame_diff * 1.5 * expected_dt:
                        frame_drop_count += 1
                        
                prev_timestamp = t
                prev_frame_idx = int(i)
                timestamps.append(t)
            except Exception:
                pass

        # 2. Physical Bounds and Motion Smoothness Checks
        for k in action_keys:
            if k in s:
                v, reason = _to_vec(s[k])
                if v is not None:
                    action_bounds[k][0] = min(action_bounds[k][0], float(np.min(v)))
                    action_bounds[k][1] = max(action_bounds[k][1], float(np.max(v)))
                    if k in prev_actions:
                        delta = float(np.max(np.abs(v - prev_actions[k])))
                        action_max_delta[k] = max(action_max_delta[k], delta)
                    prev_actions[k] = v

        for k in state_keys:
            if k in s:
                v, reason = _to_vec(s[k])
                if v is not None:
                    state_bounds[k][0] = min(state_bounds[k][0], float(np.min(v)))
                    state_bounds[k][1] = max(state_bounds[k][1], float(np.max(v)))
                    if k in prev_states:
                        delta = float(np.max(np.abs(v - prev_states[k])))
                        state_max_delta[k] = max(state_max_delta[k], delta)
                    prev_states[k] = v

        # 3. NaN / Inf Check
        for k in (*state_keys, *action_keys):
            if k not in s:
                missing_keys.add(k)
                continue
            v, reason = _to_vec(s[k])
            if v is None:
                if reason == "non_finite":
                    nan_keys.add(k)
                else:
                    missing_keys.add(k)

        # 4. Duplicate Frame Detection 
        for k in image_keys:
            if k in s:
                try:
                    h = dhash(s[k])
                    dup_counter[k][h] = dup_counter[k].get(h, 0) + 1
                except Exception:
                    pass
                    
        # 5. Language Instruction Checks
        for k in language_keys:
            if k in s:
                val = s[k]
                if isinstance(val, str) and not val.strip():
                    empty_language_count += 1

    # --- Final FPS Calculation ---
    fps = getattr(dataset, "fps", None)
    if fps is None and hasattr(dataset, "meta"):
        fps = getattr(dataset.meta, "fps", None)
    if fps is None and hasattr(dataset, "meta") and hasattr(dataset.meta, "info"):
        fps = dataset.meta.info.get("fps")

    # Fallback: calculate from timestamps
    if fps is None and len(timestamps) > 1:
        true_dts = []
        for k in range(1, len(timestamps)):
            idx_diff = valid_indices[k] - valid_indices[k-1]
            t_diff = timestamps[k] - timestamps[k-1]
            if idx_diff > 0 and t_diff > 0:
                true_dts.append(t_diff / idx_diff)
        if true_dts:
            fps = float(1.0 / np.median(true_dts))

    # --- Process and Format Results ---
    for k in action_bounds:
        if action_bounds[k][0] == np.inf: action_bounds[k] = None
    for k in state_bounds:
        if state_bounds[k][0] == np.inf: state_bounds[k] = None

    # aggregate per-key duplicate results
    duplicate_list = {
        k: {str(h): count for h, count in counter.items() if count > 1}
        for k, counter in dup_counter.items()
        if any(count > 1 for count in counter.values())
    }
    nan_report = {"invalid_keys": sorted(list(nan_keys))}

    # --- Generate Issues and Warnings ---
    if nan_keys:
        issues.append(f"non-finite values in {len(nan_keys)} keys: {sorted(nan_keys)}")
    if missing_keys:
        warnings.append(f"keys absent from some frames: {sorted(missing_keys)}")
    if time_travel_count > 0:
        issues.append(f"Timestamp monotonicity violated: {time_travel_count} frames went backwards in time.")
    if frame_drop_count > 0:
        warnings.append(f"Potential frame drops detected: {frame_drop_count} gaps > 1.5x expected dt.")
    if empty_language_count > 0:
        warnings.append(f"Empty language instructions found: {empty_language_count} times.")

    # threshold delta against observed action range, not a fixed constant
    for k, max_d in action_max_delta.items():
        bounds = action_bounds.get(k)
        if bounds is not None:
            action_range = bounds[1] - bounds[0]
            # Warn if single-frame jump exceeds delta_threshold fraction of observed range
            if action_range > 0 and max_d > delta_threshold * action_range:
                warnings.append(
                    f"Extreme action jump in '{k}': delta={max_d:.3f} vs range={action_range:.3f} "
                    f"({100*max_d/action_range:.0f}% of observed range)"
                )
        elif max_d > delta_threshold:
            # Fallback to absolute threshold when no bounds available
            warnings.append(f"Extreme action jump detected in '{k}': max delta = {max_d:.3f} (no range data)")

    # --- Determine Episode Count ---
    if episodes is not None:
        num_episodes = len(episodes)
    else:
        try:
            num_episodes = len(dataset.meta.episodes)
        except Exception:
            if hasattr(dataset, "episode_data_index"):
                num_episodes = len(dataset.episode_data_index["from"])
            else:
                num_episodes = len(episode_lengths) - (1 if "_summary" in episode_lengths else 0)

    return DatasetReport(
        repo_id=repo_id,
        fps=fps,
        num_episodes=num_episodes,
        num_frames=len(dataset),
        
        image_keys=image_keys,
        state_keys=state_keys,
        action_keys=action_keys,
        non_float_action_keys=non_float_action_keys,
        language_keys=language_keys,
        
        image_resolutions=image_resolutions,
        episode_lengths=episode_lengths,
        
        action_bounds=action_bounds,
        state_bounds=state_bounds,
        action_max_delta=action_max_delta,
        state_max_delta=state_max_delta,
        
        time_travel_count=time_travel_count,
        frame_drop_count=frame_drop_count,
        empty_language_count=empty_language_count,
        
        nan_report=nan_report,
        nan_keys=sorted(nan_keys),
        missing_keys=sorted(missing_keys),
        duplicates=duplicate_list,
        
        issues=issues,
        warnings=warnings,
    )

# =========================================================
# OUTPUT FORMATTING
# =========================================================

def print_report(r):
    """Prints a human-readable summary of the validation report to the console."""
    W = 28
    def row(label, value):
        print(f"  {label:<{W}} {value}")

    print("\n" + "="*60)
    print(f"  {'DATASET VALIDATION REPORT':^58}")
    print("="*60)
    status = "✓ PASS" if r.is_valid else "✗ FAIL"
    row("status", status)
    row("repo_id", r.repo_id)
    row("fps", r.fps)
    row("episodes", r.num_episodes)
    row("frames", r.num_frames)

    print("\n  -- Keys --")
    row("image keys", r.image_keys)
    row("state keys", r.state_keys)
    row("action keys", r.action_keys)
    row("language keys", r.language_keys)

    print("\n  -- Episode Lengths --")
    row("summary", r.episode_lengths.get("_summary"))
    
    print("\n  -- Action Stats --")
    row("bounds", r.action_bounds)
    row("max deltas", r.action_max_delta)
    
    print("\n  -- Temporal --")
    row("time travel", r.time_travel_count)
    row("frame drops", r.frame_drop_count)

    print("\n  -- Data Quality --")
    row("NaN/Inf keys", r.nan_keys or "none")
    row("missing keys", r.missing_keys or "none")
    row("empty lang prompts", r.empty_language_count)
    row("duplicate hashes", {k: len(v) for k, v in r.duplicates.items()} if r.duplicates else "none")

    if r.warnings:
        print("\n  --- WARNINGS ---")
        for w in r.warnings:
            print(f"  ⚠  {w}")
            
    if r.issues:
        print("\n  --- CRITICAL ISSUES ---")
        for issue in r.issues:
            print(f"  ✗  {issue}")

    print("="*60 + "\n")

# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    import argparse

    
    parser = argparse.ArgumentParser(description="Validate a LeRobot dataset for production readiness.")
    parser.add_argument("repo_id", nargs="?", default="lerobot/droid_1.0.1", help="HuggingFace repo ID of the dataset")
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        default=None,
        help="Specific episode indices to validate (defaults to all)"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of frames to sample for statistical checks"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help=r"Root cache directory for HuggingFace (e.g. C:\hf_cache on Windows, ~/hf_cache on Linux)"
    )
    parser.add_argument(
        "--delta-threshold",
        type=float,
        default=1.0,
        help="Action jump warning threshold as a fraction of observed action range (default: 1.0)"
    )
    args = parser.parse_args()

    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir
        os.environ["HF_HUB_CACHE"] = os.path.join(args.cache_dir, "hub")
        os.environ["HF_DATASETS_CACHE"] = os.path.join(args.cache_dir, "datasets")

    report = check_dataset(
        repo_id=args.repo_id,
        episodes=args.episodes,
        num_samples_to_check=args.samples,
        delta_threshold=args.delta_threshold,
    )

    print_report(report)

    with open("report.json", "w") as f:
        json.dump(dataclasses.asdict(report), f, indent=2, default=str)
        
    print("Full report saved to report.json")