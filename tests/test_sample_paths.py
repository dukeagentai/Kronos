import numpy as np

from model.kronos import _reduce_sample_paths


def test_reduce_sample_paths_matches_original_mean_reduction():
    batch, sample_count, pred_len, feat = 2, 3, 4, 5
    preds = np.arange(batch * sample_count * pred_len * feat, dtype=np.float32).reshape(
        batch * sample_count, pred_len, feat
    )

    reduced = _reduce_sample_paths(preds, sample_count, reduce_samples=True)

    assert reduced.shape == (batch, pred_len, feat)
    np.testing.assert_allclose(reduced, preds.reshape(batch, sample_count, pred_len, feat).mean(axis=1))


def test_reduce_sample_paths_keeps_every_sample_when_not_reducing():
    batch, sample_count, pred_len, feat = 2, 3, 4, 5
    preds = np.arange(batch * sample_count * pred_len * feat, dtype=np.float32).reshape(
        batch * sample_count, pred_len, feat
    )

    kept = _reduce_sample_paths(preds, sample_count, reduce_samples=False)

    assert kept.shape == (batch, sample_count, pred_len, feat)
    # Averaging the kept per-sample paths must reproduce the reduced-mean behavior exactly.
    np.testing.assert_allclose(kept.mean(axis=1), preds.reshape(batch, sample_count, pred_len, feat).mean(axis=1))
    # Each individual sample path must be recoverable unchanged, in original series/sample order.
    for series_idx in range(batch):
        for sample_idx in range(sample_count):
            flat_idx = series_idx * sample_count + sample_idx
            np.testing.assert_array_equal(kept[series_idx, sample_idx], preds[flat_idx])
