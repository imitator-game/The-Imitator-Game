import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Literal, get_args

import numpy as np
import torch


NormalizationMode = Literal["auto", "shared", "per_task"]
NORMALIZATION_MODES = get_args(NormalizationMode)
NORMALIZATION_STATS_FILE = "normalization_stats.json"


def resolve_normalization_mode(mode: NormalizationMode, checkpoint=None):
    """Select a new model's mode or check that a requested mode matches its checkpoint."""
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f"Unknown normalization mode: {mode}")
    if checkpoint is None:
        return "shared" if mode == "auto" else mode

    saved_mode = "shared" if checkpoint.get("normalization_stats") is not None else "per_task"
    if mode != "auto" and mode != saved_mode:
        raise ValueError(
            f"The checkpoint uses {saved_mode} normalization, but {mode} was requested. "
            f"Use --normalization-mode {saved_mode} or auto."
        )
    return saved_mode


def checkpoint_normalization_stats(checkpoint, mode: NormalizationMode = "auto"):
    """Read the policy bounds and reject incompatible evaluation modes."""
    resolve_normalization_mode(mode, checkpoint)
    return checkpoint.get("normalization_stats")


def load_normalization_metadata(checkpoint_dir):
    """Read stats beside a directory-format checkpoint, including legacy checkpoints."""
    path = Path(checkpoint_dir) / NORMALIZATION_STATS_FILE
    if not path.is_file():
        return {}
    with path.open() as stream:
        return {"normalization_stats": json.load(stream)}


def save_normalization_metadata(checkpoint_dir, stats):
    """Save bounds alongside a directory-format checkpoint."""
    path = Path(checkpoint_dir) / NORMALIZATION_STATS_FILE
    if stats is None:
        path.unlink(missing_ok=True)
        return
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(stats, stream, allow_nan=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def compute_training_stats(datasets, feature_keys):
    """Compute per-dimension bounds from the episode-filtered training tables."""
    stats = {}
    for key in feature_keys:
        values = []
        shape = tuple(datasets[0].features[key]["shape"])
        for dataset in datasets:
            if tuple(dataset.features[key]["shape"]) != shape:
                raise ValueError(f"Incompatible shape for {key} in {dataset.repo_id}")
            column = dataset.hf_dataset.with_format("numpy", columns=[key])[:][key]
            rows = np.asarray(column, dtype=np.float32)
            if rows.shape != (len(dataset.hf_dataset), *shape):
                raise ValueError(f"Invalid training column {key} in {dataset.repo_id}: {rows.shape}")
            values.append(rows)
        pooled = np.concatenate(values, axis=0)
        values.clear()
        if not len(pooled) or not np.isfinite(pooled).all():
            raise ValueError(f"Expected non-empty, finite training data for {key}")
        minimum = pooled.min(axis=0)
        maximum = pooled.max(axis=0)
        quantiles = np.quantile(pooled, [0.01, 0.99], axis=0, overwrite_input=True)
        stats[key] = {
            "min": minimum.tolist(),
            "max": maximum.tolist(),
            "q01": quantiles[0].tolist(),
            "q99": quantiles[1].tolist(),
        }
        del pooled
    return stats


def configure_training_normalization(dataset, checkpoint=None, mode: NormalizationMode = "auto"):
    """Fit a new model's bounds or restore the scale of a resumed model."""
    if resolve_normalization_mode(mode, checkpoint) == "per_task":
        return None
    if checkpoint is None:
        stats = compute_training_stats(
            dataset.lerobot_dataset.datasets, (dataset.state_key, dataset.action_key)
        )
    else:
        stats = checkpoint["normalization_stats"]
    dataset.normalizer.set_shared_stats(stats)
    dataset.stats = stats
    return stats


def validate_shared_stats(stats, *feature_keys):
    for key in feature_keys:
        bounds = stats.get(key, {})
        if bounds.get("q01") is None or bounds.get("q99") is None:
            raise ValueError(f"Shared normalization has no quantile bounds for {key!r}")


class ActionNormalizer:
    """
    Wrapper for ActionNormalizer that works with multiple datasets.
    Each dataset has its own normalization statistics.
    """

    def __init__(self):
        """Initialize empty normalizer that will be populated with dataset stats."""
        self.dataset_stats = {}  # Maps dataset_idx -> stats_dict
        self.dataset_info = {}   # Maps dataset_idx -> {repo_id, state_key, action_key}

    def set_shared_stats(self, stats: Dict) -> None:
        """Use the same fitted bounds for every registered dataset."""
        for info in self.dataset_info.values():
            validate_shared_stats(stats, info["state_key"], info["action_key"])
        self.dataset_stats = dict.fromkeys(self.dataset_stats, stats)

    def add_dataset_stats(
        self,
        dataset_idx: int,
        repo_id: str,
        stats: Dict,
        state_key: str,
        action_key: str,
        single_arm: bool = False
    ):
        """
        Add normalization statistics for a specific dataset.

        Args:
            dataset_idx: Index of the dataset in ConcatDataset
            repo_id: Repository ID
            stats: Statistics dictionary from LeRobotDataset.meta.stats
            state_key: Key for state in stats
            action_key: Key for action in stats
            single_arm: Whether to extract only right arm
        """
        self.dataset_stats[dataset_idx] = stats
        self.dataset_info[dataset_idx] = {
            'repo_id': repo_id,
            'state_key': state_key,
            'action_key': action_key,
            'single_arm': single_arm
        }

    def _extract_right_arm(self, x: torch.Tensor, single_arm: bool) -> torch.Tensor:
        """Extract right arm data from [right_arm, left_arm, right_gripper, left_gripper] layout."""
        if not single_arm:
            return x
        M = x.shape[-1] // 2
        # Right arm: indices 0 to M-2, and 2*M-2
        return torch.cat([x[..., :M-1], x[..., 2*M-2 : 2*M-1]], dim=-1)

    def normalize_state(
        self,
        state: torch.Tensor,
        dataset_idx: int,
        method: str = "bounds_q99"
    ) -> torch.Tensor:
        """
        Normalize state using dataset-specific statistics.

        Args:
            state: State tensor to normalize
            dataset_idx: Which dataset's stats to use
            method: Normalization method ("bounds" or "bounds_q99")

        Returns:
            Normalized state in [-1, 1] range
        """
        if dataset_idx not in self.dataset_stats:
            raise ValueError(f"No stats found for dataset {dataset_idx}")

        stats = self.dataset_stats[dataset_idx]
        info = self.dataset_info[dataset_idx]
        state_key = info['state_key']
        single_arm = info['single_arm']

        if state_key not in stats:
            return state

        # Get bounds
        if method == "bounds":
            s_min = stats[state_key].get("min")
            s_max = stats[state_key].get("max")
        elif method == "bounds_q99":
            s_min = stats[state_key].get("q01")
            s_max = stats[state_key].get("q99")
        else:
            raise ValueError(f"Unknown method: {method}")

        if s_min is None or s_max is None:
            return state

        # Convert to tensor
        s_min = torch.tensor(s_min, dtype=state.dtype, device=state.device)
        s_max = torch.tensor(s_max, dtype=state.dtype, device=state.device)

        # Extract right arm if needed
        s_min = self._extract_right_arm(s_min, single_arm)
        s_max = self._extract_right_arm(s_max, single_arm)

        # Normalize to [-1, 1]
        denom = s_max - s_min
        denom[denom == 0] = 1.0
        normalized = 2.0 * (state - s_min) / denom - 1.0
        normalized = torch.clamp(normalized, -1.0, 1.0)

        return normalized

    def normalize_action(
        self,
        action: torch.Tensor,
        dataset_idx: int,
        method: str = "bounds_q99"
    ) -> torch.Tensor:
        """
        Normalize action using dataset-specific statistics.

        Args:
            action: Action tensor to normalize
            dataset_idx: Which dataset's stats to use
            method: Normalization method ("bounds" or "bounds_q99")

        Returns:
            Normalized action in [-1, 1] range
        """
        if dataset_idx not in self.dataset_stats:
            raise ValueError(f"No stats found for dataset {dataset_idx}")

        stats = self.dataset_stats[dataset_idx]
        info = self.dataset_info[dataset_idx]
        action_key = info['action_key']
        single_arm = info['single_arm']

        if action_key not in stats:
            return action

        # Get bounds
        if method == "bounds":
            a_min = stats[action_key].get("min")
            a_max = stats[action_key].get("max")
        elif method == "bounds_q99":
            a_min = stats[action_key].get("q01")
            a_max = stats[action_key].get("q99")
        else:
            raise ValueError(f"Unknown method: {method}")

        if a_min is None or a_max is None:
            return action

        # Convert to tensor
        a_min = torch.tensor(a_min, dtype=action.dtype, device=action.device)
        a_max = torch.tensor(a_max, dtype=action.dtype, device=action.device)

        # Extract right arm if needed
        a_min = self._extract_right_arm(a_min, single_arm)
        a_max = self._extract_right_arm(a_max, single_arm)

        # Normalize to [-1, 1]
        denom = a_max - a_min
        denom[denom == 0] = 1.0
        normalized = 2.0 * (action - a_min) / denom - 1.0
        normalized = torch.clamp(normalized, -1.0, 1.0)

        return normalized

    def denormalize_action(
        self,
        normalized_action: torch.Tensor,
        dataset_idx: int,
        method: str = "bounds_q99"
    ) -> torch.Tensor:
        """
        Denormalize action from [-1, 1] range back to original scale.

        Args:
            normalized_action: Normalized action tensor
            dataset_idx: Which dataset's stats to use
            method: Denormalization method (must match normalization method)

        Returns:
            Denormalized action in original scale
        """
        if dataset_idx not in self.dataset_stats:
            raise ValueError(f"No stats found for dataset {dataset_idx}")

        stats = self.dataset_stats[dataset_idx]
        info = self.dataset_info[dataset_idx]
        action_key = info['action_key']
        single_arm = info['single_arm']

        if action_key not in stats:
            return normalized_action

        # Get bounds
        if method == "bounds":
            a_min = stats[action_key].get("min")
            a_max = stats[action_key].get("max")
        elif method == "bounds_q99":
            a_min = stats[action_key].get("q01")
            a_max = stats[action_key].get("q99")
        else:
            raise ValueError(f"Unknown method: {method}")

        if a_min is None or a_max is None:
            return normalized_action

        # Convert to tensor
        a_min = torch.tensor(a_min, dtype=normalized_action.dtype, device=normalized_action.device)
        a_max = torch.tensor(a_max, dtype=normalized_action.dtype, device=normalized_action.device)

        # Extract right arm if needed
        a_min = self._extract_right_arm(a_min, single_arm)
        a_max = self._extract_right_arm(a_max, single_arm)

        # Denormalize from [-1, 1]
        action = 0.5 * (normalized_action + 1.0) * (a_max - a_min) + a_min

        return action

    def denormalize_state(
        self,
        normalized_state: torch.Tensor,
        dataset_idx: int,
        method: str = "bounds_q99"
    ) -> torch.Tensor:
        """
        Denormalize state from [-1, 1] range back to original scale.

        Args:
            normalized_state: Normalized state tensor
            dataset_idx: Which dataset's stats to use
            method: Denormalization method (must match normalization method)

        Returns:
            Denormalized state in original scale
        """
        if dataset_idx not in self.dataset_stats:
            raise ValueError(f"No stats found for dataset {dataset_idx}")

        stats = self.dataset_stats[dataset_idx]
        info = self.dataset_info[dataset_idx]
        state_key = info['state_key']
        single_arm = info['single_arm']

        if state_key not in stats:
            return normalized_state

        # Get bounds
        if method == "bounds":
            s_min = stats[state_key].get("min")
            s_max = stats[state_key].get("max")
        elif method == "bounds_q99":
            s_min = stats[state_key].get("q01")
            s_max = stats[state_key].get("q99")
        else:
            raise ValueError(f"Unknown method: {method}")

        if s_min is None or s_max is None:
            return normalized_state

        # Convert to tensor
        s_min = torch.tensor(s_min, dtype=normalized_state.dtype, device=normalized_state.device)
        s_max = torch.tensor(s_max, dtype=normalized_state.dtype, device=normalized_state.device)

        # Extract right arm if needed
        s_min = self._extract_right_arm(s_min, single_arm)
        s_max = self._extract_right_arm(s_max, single_arm)

        # Denormalize from [-1, 1]
        state = 0.5 * (normalized_state + 1.0) * (s_max - s_min) + s_min

        return state
