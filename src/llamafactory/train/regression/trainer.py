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
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Trainer
from typing_extensions import override

from ..callbacks import SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from transformers import EvalPrediction, PreTrainedModel, ProcessorMixin

    from ...hparams import FinetuningArguments


class RegressionModel(torch.nn.Module):
    r"""Map a text to one number: the encoder's last-token embedding, L2-normalized, through an MLP head.

    This is how Qwen3-Embedding pools a text. The head is LayerNorm, Dropout, Linear, GELU, Dropout, Linear.
    """

    accepts_loss_kwargs = True  # the Trainer then passes `num_items_in_batch`: the targets in the optimizer step

    def __init__(self, encoder: "PreTrainedModel", head_hidden: int, dropout: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config  # read by the Trainer and by DeepSpeed's `auto` bucket sizes
        hidden_size = encoder.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, head_hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(head_hidden, 1),
        )

    def forward(
        self,
        input_ids: "torch.Tensor",
        attention_mask: Optional["torch.Tensor"] = None,
        position_ids: Optional["torch.Tensor"] = None,
        last_index: Optional["torch.Tensor"] = None,
        labels: Optional["torch.Tensor"] = None,
        num_items_in_batch: Optional["torch.Tensor"] = None,
    ) -> dict[str, "torch.Tensor"]:
        hidden_states = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids
        ).last_hidden_state
        if last_index is not None:  # packed texts in one sequence
            pooled = hidden_states[0, last_index]
        else:  # right padding
            rows = torch.arange(hidden_states.size(0), device=hidden_states.device)
            pooled = hidden_states[rows, attention_mask.sum(dim=-1) - 1]

        embedding = F.normalize(pooled.float(), p=2, dim=-1)
        preds = self.head(embedding.to(self.head[-1].weight.dtype)).float().view(-1)
        outputs = {"preds": preds}
        if labels is not None:
            # The sum over this batch divided by the targets of the whole step, on all devices: every text weighs
            # the same, however many texts a packed row holds.
            num_targets = num_items_in_batch if num_items_in_batch is not None else labels.numel()
            outputs["loss"] = (preds - labels.float()).pow(2).sum() / num_targets

        return outputs


class RegressionTrainer(Trainer):
    r"""Trainer that gives the newly initialized head its own learning rate and no weight decay."""

    def __init__(
        self, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args
        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)

        if self.optimizer is None:
            head_lr = self.finetuning_args.regression_head_lr
            if head_lr is None:
                head_lr = self.args.learning_rate

            decay_parameters = set(self.get_decay_parameter_names(self.model))
            param_groups = defaultdict(list)
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    if name.startswith("head."):
                        param_groups[(head_lr, 0.0)].append(param)
                    else:
                        weight_decay = self.args.weight_decay if name in decay_parameters else 0.0
                        param_groups[(self.args.learning_rate, weight_decay)].append(param)

            optim_class, optim_kwargs = self.get_optimizer_cls_and_kwargs(self.args, self.model)
            self.optimizer = optim_class(
                [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in param_groups.items()],
                **optim_kwargs,
            )

        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)


def compute_regression_metrics(eval_preds: "EvalPrediction") -> dict[str, float]:
    r"""MSE and MAE in the units of the targets, and Pearson and Spearman correlation."""
    from scipy.stats import spearmanr

    preds = np.asarray(eval_preds.predictions, dtype=np.float64).reshape(-1)
    labels = np.asarray(eval_preds.label_ids, dtype=np.float64).reshape(-1)
    error = preds - labels
    return {
        "mse": float(np.mean(error**2)),
        "mae": float(np.mean(np.abs(error))),
        "pearson": float(np.corrcoef(preds, labels)[0, 1]),
        "spearman": float(spearmanr(preds, labels)[0]),
    }
