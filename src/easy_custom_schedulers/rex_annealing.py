from .base import SdScriptsStepCountScheduler


class RexAnnealingWarmRestarts(SdScriptsStepCountScheduler):
    # d is stored in the param groups ("rex_d") so it is restored with the optimizer state on resume

    def __init__(self, *args, d: float = 0.9, **kwargs):
        self.d = d
        super().__init__(*args, **kwargs)

    def _setup_extra_group(self, group):
        group.setdefault("rex_d", self.d)

    def _validate_extra_group(self, group, index: int):
        if "rex_d" not in group:
            raise KeyError(
                f"param 'rex_d' is not specified in param_groups[{index}] when resuming an optimizer"
            )

    def _compute_lr(self, group) -> float:
        lr = self._warmup_or_min_lr(group)
        if lr is not None:
            return lr
        lr_range = group["current_max_lr"] - group["min_lr"]
        progress = self._progress(group)
        d = group["rex_d"]
        divider = (1 - d) + (d * (1 - progress))
        return group["min_lr"] + lr_range * ((1 - progress) / divider)
