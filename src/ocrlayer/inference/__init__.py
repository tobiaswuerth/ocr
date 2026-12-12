import logging

# torch.nn.attention.varlen loads torch's flop counter, which warns on CUDA builds without Triton (always so on
# Windows) that it cannot count Triton's flops; ocr-layers counts none, and the warning would open every run.
logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
