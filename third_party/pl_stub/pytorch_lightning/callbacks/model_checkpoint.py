"""Stub for ``pytorch_lightning.callbacks.model_checkpoint``.

Only :class:`ModelCheckpoint` is needed to unpickle the AdaFace checkpoints.
It stores the pickled state but is never used for training or checkpointing.
"""


class ModelCheckpoint:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2:
            state = state[1]
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None
