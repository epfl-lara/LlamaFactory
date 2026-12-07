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

import json
import os
from typing import TYPE_CHECKING, Optional

import torch

from ...data import RegressionDataCollator, get_dataset, get_template_and_fix_tokenizer
from ...extras.logging import get_logger
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from .trainer import RegressionModel, RegressionTrainer, compute_regression_metrics


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, ModelArguments


logger = get_logger(__name__)


def run_regression(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(
        template, model_args, data_args, training_args, stage="regression", **tokenizer_module
    )
    encoder = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    model = RegressionModel(encoder, finetuning_args.regression_head_hidden, finetuning_args.regression_dropout)
    trainer = RegressionTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_collator=RegressionDataCollator(tokenizer=tokenizer),
        callbacks=callbacks,
        compute_metrics=compute_regression_metrics,
        **dataset_module,
        **tokenizer_module,
    )

    train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    save_regression_model(trainer, model_args, data_args, finetuning_args)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    if trainer.is_world_process_zero() and finetuning_args.plot_loss:
        plot_loss(training_args.output_dir, keys=["loss", "eval_loss", "eval_mse"])

    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


def save_regression_model(
    trainer: "RegressionTrainer",
    model_args: "ModelArguments",
    data_args: "DataArguments",
    finetuning_args: "FinetuningArguments",
) -> None:
    r"""Write the model to `output_dir`: `encoder/` (Hugging Face format, bf16), `head.pt` and `config.json`.

    `config.json` holds the head width, the token limit and the keys of `regression_metadata`.
    """
    state_dict = trainer.accelerator.get_state_dict(trainer.model_wrapped)  # every process takes part
    if not trainer.is_world_process_zero():
        return

    output_dir = trainer.args.output_dir
    encoder_dir = os.path.join(output_dir, "encoder")
    encoder_state = {
        k[len("encoder.") :]: v.to(torch.bfloat16) for k, v in state_dict.items() if k.startswith("encoder.")
    }
    trainer.accelerator.unwrap_model(trainer.model).encoder.save_pretrained(encoder_dir, state_dict=encoder_state)
    trainer.processing_class.save_pretrained(encoder_dir)
    torch.save(
        {k: v.float() for k, v in state_dict.items() if k.startswith("head.")}, os.path.join(output_dir, "head.pt")
    )

    config = {}
    if finetuning_args.regression_metadata is not None:
        with open(os.path.join(data_args.dataset_dir, finetuning_args.regression_metadata), encoding="utf-8") as f:
            config.update(json.load(f))

    config.update(
        base_model=model_args.model_name_or_path,
        head_hidden=finetuning_args.regression_head_hidden,
        max_length=data_args.cutoff_len,
    )
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    logger.info_rank0(f"Regression model saved to {output_dir}.")
