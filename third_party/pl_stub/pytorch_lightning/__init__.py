"""Minimal stub package.

The official AdaFace checkpoints were serialised with PyTorch Lightning, so
unpickling them references ``pytorch_lightning.callbacks.model_checkpoint``.
This stub provides just enough surface for ``torch.load`` to succeed without
pulling the full Lightning dependency into the project environment.
"""
