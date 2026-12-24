"""Helpers for extracting the total step count from a running sd-scripts process.

sd-scripts finalizes ``args.max_train_steps`` before the optimizer and (custom) scheduler are
created:

- ``--max_train_epochs`` is resolved into ``args.max_train_steps`` by
  ``verify_training_args`` / the trainer before ``get_optimizer``/``get_scheduler`` runs.
- On resume, the state dict restores ``max_train_steps`` as well.

So ``args.max_train_steps`` is already the final total step count at the moment a scheduler
constructed from ``--lr_scheduler`` is created. These helpers locate that value at runtime so
you do not have to pass ``num_steps``/``total_steps`` explicitly.
"""

import sys

__all__ = ["get_total_steps_from_sd_scripts", "resolve_num_steps_from_sd_scripts"]


def get_total_steps_from_sd_scripts(
    default: int | None = None, _skip_frames: int = 1
) -> int | None:
    """Return the total training step count of the enclosing sd-scripts run, if any.

    Walks the call stack looking for an ``args`` namespace that has ``max_train_steps`` set
    (sd-scripts training scripts and their trainer classes). Returns ``default`` if no sd-scripts
    frame with a resolved ``max_train_steps`` is found.

    ``args.max_train_steps`` is final at scheduler-construction time in sd-scripts: the
    epoch-based override has already been applied, and resuming restores it from the state dict.

    ``_skip_frames`` is for internal use: the number of frames between the caller and this
    function to skip before starting the search (1 = the caller's frame is the first inspected).
    """
    frame = sys._getframe(_skip_frames)
    while frame is not None:
        for namespace in (frame.f_locals, frame.f_globals):
            args = namespace.get("args")
            max_train_steps = getattr(args, "max_train_steps", None)
            if max_train_steps is not None:
                return int(max_train_steps)
        frame = frame.f_back
    return default


def resolve_num_steps_from_sd_scripts(num_steps, total_steps):
    """Resolve num_steps/total_steps, falling back to the enclosing sd-scripts run's total.

    Kept for backwards compatibility: ``resolve_num_steps`` now performs this same
    sd-scripts auto-detection itself when neither argument is given, so scheduler classes no
    longer need to call this explicitly. If neither argument is given and no sd-scripts run is
    detected, raises ValueError with a helpful message.
    """
    from .base import resolve_num_steps

    if num_steps is None and total_steps is None:
        detected = get_total_steps_from_sd_scripts()
        if detected is None:
            raise ValueError(
                "one of num_steps or total_steps must be specified, and no enclosing "
                "sd-scripts run with a resolved args.max_train_steps was found on the call "
                "stack. Pass num_steps=<args.max_train_steps> in --lr_scheduler_args."
            )
        return resolve_num_steps(detected, None)
    return resolve_num_steps(num_steps, total_steps)
