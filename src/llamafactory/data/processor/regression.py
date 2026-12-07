# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ...extras.constants import IGNORE_INDEX
from .processor_utils import DatasetProcessor, greedy_knapsack


@dataclass
class RegressionDatasetProcessor(DatasetProcessor):
    r"""Tokenize the prompt as plain text and read the numeric target from the response.

    No chat template is applied: the tokenizer adds its own special tokens, e.g. the `<|endoftext|>` that
    Qwen3-Embedding appends and pools. `labels` holds one target per text.
    """

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        texts, targets = [], []
        for prompt, response in zip(examples["_prompt"], examples["_response"]):
            if len(response) != 1:
                raise ValueError(f"A regression example needs one response, its numeric target: {prompt}.")

            target = float(response[0]["content"])
            if target == IGNORE_INDEX:  # the Trainer leaves such labels out of the loss normalization
                raise ValueError(f"A regression target cannot be {IGNORE_INDEX}; shift or scale the targets.")

            texts.append(prompt[-1]["content"])
            targets.append(target)

        input_ids = self.tokenizer(texts, truncation=True, max_length=self.data_args.cutoff_len)["input_ids"]
        return {"input_ids": input_ids, "labels": [[target] for target in targets]}

    def print_data_example(self, example: dict[str, list[Any]]) -> None:
        print("input_ids:\n{}".format(example["input_ids"]))
        print("inputs:\n{}".format(self.tokenizer.decode(example["input_ids"], skip_special_tokens=False)))
        print("targets:\n{}".format(example["labels"]))


@dataclass
class PackedRegressionDatasetProcessor(RegressionDatasetProcessor):
    r"""Pack texts into rows of at most `cutoff_len` tokens.

    Position ids restart at every text, which FlashAttention-2 reads as separate sequences (`neat_packing`).
    `labels` holds the targets of a row's texts in order.
    """

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        encoded = super().preprocess_dataset(examples)
        lengths = [len(input_ids) for input_ids in encoded["input_ids"]]
        length2indexes = defaultdict(list)
        for index, length in enumerate(lengths):
            length2indexes[length].append(index)

        model_inputs = defaultdict(list)
        for knapsack in greedy_knapsack(lengths, self.data_args.cutoff_len):
            input_ids, position_ids, labels = [], [], []
            for length in knapsack:
                index = length2indexes[length].pop()
                input_ids += encoded["input_ids"][index]
                position_ids += list(range(length))
                labels += encoded["labels"][index]

            model_inputs["input_ids"].append(input_ids)
            model_inputs["position_ids"].append(position_ids)
            model_inputs["labels"].append(labels)

        return model_inputs
