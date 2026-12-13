import torch

# pytest-xdist runs a worker per core already: PyTorch's own pool of a thread per core in every worker oversubscribes
# the cores until the tiny model's tests take seconds instead of a fifth of one.
torch.set_num_threads(1)
