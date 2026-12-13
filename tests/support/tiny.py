from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    LightOnOcrConfig,
    LightOnOcrForConditionalGeneration,
    LightOnOcrProcessor,
    PixtralImageProcessor,
    PreTrainedTokenizerFast,
)

IMAGE, BREAK, END = "<|image_pad|>", "<|vision_pad|>", "<|vision_end|>"
START, STOP, PAD, UNKNOWN = "<|im_start|>", "<|im_end|>", "<|endoftext|>", "[UNK]"
WORDS = ("user", "assistant", "grounding", "the", "river", "stone", "garden", "#", "$$")
NAMES = (PAD, STOP, START, IMAGE, BREAK, END, UNKNOWN, *WORDS)
PATCH, MERGE, SIDE, WIDTH = 14, 2, 56, 16
SEED = 7
STRENGTH = 1.0  # large random weights make each next token depend on what came before
TEMPLATE = "".join(
    [
        "{% for message in messages %}",
        f"{START} {{{{ message.role }}}} ",
        "{% for part in message.content %}{% if part.type == 'image' %}",
        f"{IMAGE} ",
        "{% else %}{{ part.text }} {% endif %}{% endfor %}",
        f"{STOP} {{% endfor %}}",
        f"{{% if add_generation_prompt %}}{START} assistant {{% endif %}}",
    ]
)


if TYPE_CHECKING:
    from collections.abc import Callable


class Saved(Protocol):
    def save_pretrained(self, folder: Path) -> object: ...


def _tokenizer() -> PreTrainedTokenizerFast:
    model = Tokenizer(WordLevel({name: at for at, name in enumerate(NAMES)}, unk_token=UNKNOWN))
    model.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=model,
        unk_token=UNKNOWN,
        pad_token=PAD,
        eos_token=STOP,
        additional_special_tokens=[START, IMAGE, BREAK, END],
        extra_special_tokens={"image_token": IMAGE, "image_break_token": BREAK, "image_end_token": END},
    )


def tiny_model(folder: Path) -> Path:
    tokenizer = _tokenizer()
    pictures = PixtralImageProcessor(size={"longest_edge": SIDE}, patch_size=PATCH)
    processor = LightOnOcrProcessor(
        image_processor=pictures,
        tokenizer=tokenizer,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        chat_template=TEMPLATE,
    )
    config = LightOnOcrConfig(
        vision_config={
            "model_type": "pixtral",
            "hidden_size": WIDTH,
            "intermediate_size": WIDTH * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": WIDTH // 2,
            "image_size": SIDE,
            "patch_size": PATCH,
        },
        text_config={
            "model_type": "qwen3",
            "hidden_size": WIDTH,
            "intermediate_size": WIDTH * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": WIDTH // 2,
            "vocab_size": len(tokenizer),
            "max_position_embeddings": 8192,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        },
        image_token_id=NAMES.index(IMAGE),
        spatial_merge_size=MERGE,
    )
    seeded = cast("Callable[[int], object]", torch.manual_seed)
    _ = seeded(SEED)
    net = LightOnOcrForConditionalGeneration(config)
    with torch.no_grad():
        for weights in net.parameters():
            _ = weights.normal_(0, STRENGTH)
    made: tuple[object, ...] = (net, processor)
    for each in made:
        _ = cast("Saved", cast("object", each)).save_pretrained(folder)
    return folder
