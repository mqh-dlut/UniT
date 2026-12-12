"""Aggregate downstream validation logs at the end of training."""
# 训练结束后的指标汇总

import json
import math
from statistics import mean

POSITION_TARGET_MM = 4.256050242111087
ROTATION_TARGET = 0.11897244527935982


def summarize_rotation(log_path, output_path=None, expected_final_epoch=399):
    """Report original 3D quaternion-angle loss as rotation error, averaged over the last 10 validations."""
    rows = []
    last_epoch = None
    with open(log_path) as f:
        for line in f:
            row = json.loads(line)
            last_epoch = row['epoch']
            if 'val_loss' in row:
                assert math.isfinite(row['val_loss'])
                if 'val_rotation_loss' in row:
                    assert row['val_rotation_loss'] == row['val_loss']
                rows.append(row)
    assert last_epoch == expected_final_epoch
    assert len(rows) >= 10 and len({r['epoch'] for r in rows}) == len(rows)
    assert all(b['epoch'] - a['epoch'] == 10 for a, b in zip(rows, rows[1:]))
    tail = rows[-10:]
    result = dict(task='3Dpose', validation_count=len(rows), last_epoch=last_epoch,
                  last10_epochs=[r['epoch'] for r in tail], rotation_rad=mean(r['val_loss'] for r in tail),
                  val_loss=mean(r['val_loss'] for r in tail), aggregation='unchanged mean of validation batch means, then last 10 validations')
    if output_path:
        with open(output_path, 'x') as f:
            json.dump(result, f, indent=2)
    return result


def summarize_pose(log_path, output_path=None, expected_final_epoch=399):
    """Summarize only the last 10 complete validation records; position reported in mm."""
    vals = []
    last_epoch = None
    with open(log_path) as f:
        for line in f:
            row = json.loads(line)
            last_epoch = row['epoch']
            if 'val_linear_loss' in row and 'val_rotation_loss' in row:
                assert all(math.isfinite(row[k]) for k in ('val_linear_loss', 'val_rotation_loss'))
                vals.append(row)
    assert last_epoch == expected_final_epoch, (last_epoch, expected_final_epoch)
    assert len(vals) >= 10
    assert len({r['epoch'] for r in vals}) == len(vals)
    assert all(b['epoch'] - a['epoch'] == 10 for a, b in zip(vals, vals[1:]))
    tail = vals[-10:]
    position = mean(r['val_linear_loss'] for r in tail) * 1000
    rotation = mean(r['val_rotation_loss'] for r in tail)
    result = dict(validation_count=len(vals), last_epoch=last_epoch,
                  last10_epochs=[r['epoch'] for r in tail],
                  position_mm=position, rotation_rad=rotation,
                  target_position_mm=POSITION_TARGET_MM, target_rotation_rad=ROTATION_TARGET,
                  meets_targets=position < POSITION_TARGET_MM and rotation < ROTATION_TARGET,
                  max_relative_error=max(position / POSITION_TARGET_MM, rotation / ROTATION_TARGET),
                  mean_relative_error=(position / POSITION_TARGET_MM + rotation / ROTATION_TARGET) / 2)
    if output_path:
        with open(output_path, 'x') as f:
            json.dump(result, f, indent=2)
    return result


def summarize_classification(log_path, output_path=None, expected_final_epoch=399):
    """Average the last 10 complete classification validations without changing metric definitions."""
    vals = []
    last_epoch = None
    with open(log_path) as f:
        for line in f:
            row = json.loads(line)
            last_epoch = row['epoch']
            if 'accuracy' in row:
                assert math.isfinite(row['accuracy']) and 0 <= row['accuracy'] <= 1
                assert math.isfinite(row['val_loss'])
                vals.append(row)
    assert last_epoch == expected_final_epoch and len(vals) >= 10
    assert len({r['epoch'] for r in vals}) == len(vals)
    assert all(b['epoch'] - a['epoch'] == 10 for a, b in zip(vals, vals[1:]))
    tail = vals[-10:]
    acc = mean(r['accuracy'] for r in tail)
    result = dict(task='classification', validation_count=len(vals), last_epoch=last_epoch,
                  last10_epochs=[r['epoch'] for r in tail], accuracy=acc, overall_accuracy=acc,
                  overall_accuracy_percent=acc*100, val_loss=mean(r['val_loss'] for r in tail),
                  aggregation='original sample-weighted overall accuracy and mean of validation batch losses, then last 10 validations')
    if all('val_macro_accuracy' in r for r in tail):
        result['macro_accuracy'] = mean(r['val_macro_accuracy'] for r in tail)
    names=['column','cuboid','dots','edge','hexagon','moon','ring','triangles','wave']
    result['per_class_accuracy'] = {n:mean(r['val_class_accuracy_'+n] for r in tail)
                                    for n in names if all('val_class_accuracy_'+n in r for r in tail)}
    result['per_class_validation_count'] = {n:tail[-1]['val_class_count_'+n]
                                           for n in names if 'val_class_count_'+n in tail[-1]}
    if output_path:
        with open(output_path, 'x') as f:
            json.dump(result, f, indent=2)
    return result


def summarize_weighted_classification(log_path, output_path=None, expected_final_epoch=399):
    """Preserve classification metrics and add the last-ten sample-weighted CE."""
    result = summarize_classification(log_path, expected_final_epoch=expected_final_epoch)
    with open(log_path) as f:
        validations = [row for line in f if 'accuracy' in (row := json.loads(line))]
    tail = validations[-10:]
    for row in tail:
        assert math.isfinite(row['val_loss_sample_weighted'])
        assert row['val_sample_count'] == 618
        assert row['accuracy'] == row['val_correct_count'] / row['val_sample_count']
        assert sum(row['val_class_count_' + name] for name in result['per_class_accuracy']) == 618
    result['val_loss_sample_weighted'] = mean(row['val_loss_sample_weighted'] for row in tail)
    result['validation_samples'] = 618
    result['sample_weighted_loss_aggregation'] = 'sum(batch CE mean * batch sample count) / 618, then mean of last 10 validations'
    if output_path:
        with open(output_path, 'x') as f:
            json.dump(result, f, indent=2)
    return result


def summarize_force(log_path, output_path=None, expected_final_epoch=399):
    """Average the last 10 full validation RMSEs in the original force units."""
    vals = []
    last_epoch = None
    keys = ['val_loss', 'val_rmse', 'val_rmse_fx', 'val_rmse_fy', 'val_rmse_fz']
    with open(log_path) as f:
        for line in f:
            row = json.loads(line)
            last_epoch = row['epoch']
            if 'val_rmse' in row:
                assert all(k in row and math.isfinite(row[k]) for k in keys)
                vals.append(row)
    assert last_epoch == expected_final_epoch and len(vals) >= 10
    assert len({r['epoch'] for r in vals}) == len(vals)
    assert all(b['epoch'] - a['epoch'] == 10 for a, b in zip(vals, vals[1:]))
    tail = vals[-10:]
    result = dict(task='force_regression', validation_count=len(vals), last_epoch=last_epoch,
                  last10_epochs=[r['epoch'] for r in tail],
                  force_units='unknown_unconfirmed_original_csv_units',
                  **{k:mean(r[k] for r in tail) for k in keys})
    for k in ['val_mae_fx', 'val_mae_fy', 'val_mae_fz']:
        if all(k in r for r in tail):
            result[k] = mean(r[k] for r in tail)
    result['aggregation'] = 'unchanged sample-weighted per-validation raw force RMSE, then arithmetic mean of last 10 validations'
    if output_path:
        with open(output_path, 'x') as f:
            json.dump(result, f, indent=2)
    return result
