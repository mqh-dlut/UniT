"""Read cached 6D pose samples and verify the preprocessing that produced them."""
# 历史缓存实验, 读取预先分离的图像

import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from UniT.dataset.tactile_perception_dataset import TactilePerceptionDataset
from UniT.dataset import dual_branch_preprocess, dual_branch_preprocess_frozen


class DualBranchTactilePerceptionDataset(TactilePerceptionDataset):
    preprocessing = dual_branch_preprocess_frozen

    def __init__(self, shape_meta, dataset_path, cache_path, horizon=1,
                 seed=42, val_ratio=0.1, max_train_episodes=None,
                 resized_image_shape=(128, 160), data_type='6Dpose',
                 second_branch_mode='binary_marker'):
        self.cache_path = Path(cache_path)
        self.manifest = json.loads((self.cache_path / 'manifest.json').read_text())
        expected = dict(source_path=str(Path(dataset_path).resolve()), horizon=horizon,
                        seed=seed, val_ratio=val_ratio, max_train_episodes=max_train_episodes,
                        resized_image_shape=list(resized_image_shape), data_type=data_type,
                        second_branch_mode=second_branch_mode)
        if self.manifest['dataset_parameters'] != expected:
            raise ValueError('Cache parameters differ from requested dataset')
        if not self.manifest['verification']['exact_equal']:
            raise ValueError('Cache has not passed pixel equality verification')
        digest = hashlib.sha256(Path(self.preprocessing.__file__).read_bytes()).hexdigest()
        if digest != self.manifest['preprocess_sha256']:
            raise ValueError('Original preprocessing implementation changed')
        self.shape_meta = shape_meta
        self.data_type = data_type
        self.resized_image_shape = resized_image_shape
        self.val_mask = np.load(self.cache_path / 'val_mask.npy')
        self.sample_ids = np.load(self.cache_path / 'train_sample_ids.npy')
        self._arrays = None
        print('[6D pose cache] train samples:', len(self), 'validation samples:',
              self.manifest['validation_samples'], 'verified exact float32 HWC')

    def get_validation_dataset(self):
        result = copy.copy(self)
        result.sample_ids = np.load(self.cache_path / 'val_sample_ids.npy')
        result.val_mask = ~self.val_mask
        result._arrays = None
        return result

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        if self._arrays is None:
            self._arrays = {k: np.load(self.cache_path / (k + '.npy'), mmap_mode='r')
                            for k in ('image', 'surface_image', 'marker_image', '6Dpose')}
        sample_id = int(self.sample_ids[idx])
        return {k: np.array(v[sample_id], copy=True) for k, v in self._arrays.items()}


class LegacyDualBranchTactilePerceptionDataset(DualBranchTactilePerceptionDataset):
    """Use the original, unpinned preprocessing for its historical cache."""

    preprocessing = dual_branch_preprocess
