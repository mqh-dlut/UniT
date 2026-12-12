"""Original force task using only verified cached RGB and raw force labels."""
# baseline 力回归, 数据集tacverse_force_regression_dual/cache_copy1（RGB）
#! 注意是否进行RGB->BGR的转换

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from UniT.dataset.tacverse_dual_branch_force_dataset import TactileForceRegressionDataset as OriginalRGBDataset


class TactileForceRegressionDataset(OriginalRGBDataset):
    def __init__(self, dataset_path, cache_path, image_shape=(128, 160)):
        super().__init__(dataset_path=dataset_path, image_shape=image_shape)
        self.cache_path = Path(cache_path)
        self.manifest = json.loads((self.cache_path / 'manifest.json').read_text())
        expected = dict(source_path=str(Path(dataset_path).resolve()),
                        image_shape=list(image_shape), second_branch_mode='binary_marker')
        if self.manifest['dataset_parameters'] != expected:
            raise ValueError('Force RGB cache source or resolution mismatch')
        verification = self.manifest['verification']
        if not verification['exact_equal'] or verification['max_absolute_difference'] != 0:
            raise ValueError('Force cache lacks exact preprocessing verification')
        from UniT.dataset import dual_branch_preprocess_frozen
        digest = hashlib.sha256(Path(dual_branch_preprocess_frozen.__file__).read_bytes()).hexdigest()
        if digest != self.manifest['preprocess_sha256']:
            raise ValueError('Force cache preprocessing provenance mismatch')
        for name, ids in [('train_indices', self.indices), ('val_indices', self.val_indices),
                          ('test_indices', self.test_indices)]:
            if not np.array_equal(ids, np.load(self.cache_path / (name + '.npy'))):
                raise ValueError('Force cache fixed split mismatch: ' + name)
        self._rgb_force_arrays = None
        print('[TacVerse force baseline cache] train/val/test:', len(self.indices), len(self.val_indices),
              len(self.test_indices), '; model input is the cached image in BGR order', flush=True)

    def __getitem__(self, idx):
        if self._rgb_force_arrays is None:
            self._rgb_force_arrays = {key: np.load(self.cache_path / (key + '.npy'), mmap_mode='r')
                                      for key in ('image', 'force')}
        sample_id = int(self.indices[idx])
        result = {key: torch.from_numpy(np.array(array[sample_id], copy=True))
                  for key, array in self._rgb_force_arrays.items()}
        
        # 是否进行RGB->BGR转换
        result['image'] = result['image'].flip(-1) 
        
        return result
