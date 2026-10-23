"""Tiny correctness tests are faster and more reproducible with one CPU thread."""

import torch

torch.set_num_threads(1)
