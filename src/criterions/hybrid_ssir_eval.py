from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.criterions.multi_task_regression import (
    _unpack_predictions,
    masked_temporal_mean,
    safe_pearson,
)
from src.data.batch_layout import BatchLayout
from src.utils.AcousticParameterUtils import (
    AcousticParameterAnalyzer,
    SparseStochasticIRModel,
)
from src.utils.iqr_method import filter_by_quartiles

SAMPLE_RATE = 16000
HYBRID_RAP_TARGETS: tuple[str, ...] = (
    "sti",
    "alcons",
    "tr",
    "edt",
    "c80",
    "c50",
    "d50",
    "ts",
)
HYBRID_EVAL_TARGETS: tuple[str, ...] = (*HYBRID_RAP_TARGETS, "volume", "dist_src")


def _synthesize_and_analyze(
    params: tuple[float, float, float, int, AcousticParameterAnalyzer],
) -> dict[str, float] | None:
    ti_hat, td_hat, volume_hat, seed, analyzer = params
    ti = ti_hat if ti_hat > 1e-3 else 1e-3
    td = td_hat if td_hat > 0.1 else 0.1
    vol = min(max(volume_hat, 1.0), 1e7)

    try:
        rir = SparseStochasticIRModel(
            Ti=ti,
            Td=td,
            volume=vol,
            mu_Th=0.0399,
            fs=SAMPLE_RATE,
            seed=seed,
        )()
        assert isinstance(rir, torch.Tensor)
        metrics = analyzer.analyze(rir, sample_rate=SAMPLE_RATE)
        metrics["d50"] = metrics["d50"] / 100.0
        return metrics
    except Exception:
        return None


class HybridSSIREvalAdapter(nn.Module):
    """Evaluate hybrid (Th, Tt, volume, dist_src) predictions via Monte Carlo SSIR synthesis."""

    def __init__(self, iter_times: int = 20, max_workers: int = 8) -> None:
        super().__init__()
        self.iter_times = iter_times
        self.max_workers = max_workers
        self.analyzer = AcousticParameterAnalyzer()
        self.l1 = nn.L1Loss()

    def forward(
        self,
        predictions: Mapping[str, Any],
        groundtruth: Mapping[str, torch.Tensor],
        padding_mask: torch.Tensor | None = None,
        *,
        layout: BatchLayout | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        pred_map, resolved_mask = _unpack_predictions(predictions, padding_mask)
        if layout is None:
            layout = predictions.get("layout")

        th_hat = masked_temporal_mean(
            pred_map["Th"].float(), resolved_mask, layout=layout
        )
        tt_hat = masked_temporal_mean(
            pred_map["Tt"].float(), resolved_mask, layout=layout
        )
        volume_hat = masked_temporal_mean(
            pred_map["volume"].float(), resolved_mask, layout=layout
        )
        dist_src_hat = masked_temporal_mean(
            pred_map["dist_src"].float(), resolved_mask, layout=layout
        )

        device = th_hat.device
        batch_size = th_hat.shape[0]

        th_cpu = th_hat.detach().cpu().tolist()
        tt_cpu = tt_hat.detach().cpu().tolist()
        vol_linear_cpu = torch.pow(
            10.0, volume_hat.detach().cpu().clamp(max=7.0)
        ).tolist()

        rap_estimates: dict[str, torch.Tensor] = {
            target: torch.zeros(batch_size, dtype=torch.float32, device=device)
            for target in HYBRID_RAP_TARGETS
        }

        for idx in range(batch_size):
            seeds = torch.randint(3200, 4000, (self.iter_times,)).tolist()
            params = [
                (
                    float(th_cpu[idx]),
                    float(tt_cpu[idx]),
                    float(vol_linear_cpu[idx]),
                    int(seed),
                    self.analyzer,
                )
                for seed in seeds
            ]

            if self.max_workers > 1 and self.iter_times > 1:
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    raw_results = list(executor.map(_synthesize_and_analyze, params))
            else:
                raw_results = [_synthesize_and_analyze(p) for p in params]

            valid_results = [r for r in raw_results if r is not None]
            for target in HYBRID_RAP_TARGETS:
                vals = [r[target] for r in valid_results if np.isfinite(r[target])]
                if not vals:
                    mean_val = 0.0
                else:
                    arr = np.asarray(vals, dtype=np.float64)
                    filtered, _ = filter_by_quartiles(arr)
                    mean_val = (
                        float(np.mean(filtered))
                        if filtered.size > 0
                        else float(np.mean(arr))
                    )
                rap_estimates[target][idx] = round(mean_val, 4)

        all_estimates: dict[str, torch.Tensor] = {
            **rap_estimates,
            "volume": volume_hat,
            "dist_src": dist_src_hat,
        }

        l1_losses: dict[str, torch.Tensor] = {}
        corrcoefs: dict[str, torch.Tensor] = {}
        for target in HYBRID_EVAL_TARGETS:
            if target not in groundtruth:
                continue
            gt = groundtruth[target].float()
            est = all_estimates[target].to(device=gt.device, dtype=torch.float32)
            l1_losses[target] = self.l1(est, gt)
            corrcoefs[target] = safe_pearson(est, gt)

        return l1_losses, corrcoefs
