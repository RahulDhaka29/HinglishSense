import os
import gc
import math

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP

from datasets import load_from_disk

from transformers import (
    AutoModel,
    AutoTokenizer,
    DataCollatorWithPadding,
    DataCollatorForTokenClassification,
    set_seed
)


TASKS = ["LID", "MLI", "POS", "NER"]

NUM_LABELS = {
    "LID": 3,
    "MLI": 2,
    "POS": 14,
    "NER": 10
}

MODEL_NAME = "FacebookAI/xlm-roberta-base"

MODEL_REVISION = (
    "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
)

SEED = 42


class SharedMultitaskXLMR(nn.Module):

    def __init__(self, encoder):

        super().__init__()

        self.encoder = encoder

        hidden_size = encoder.config.hidden_size

        self.dropout = nn.Dropout(0.1)

        self.token_heads = nn.ModuleDict({

            task: nn.Linear(
                hidden_size,
                NUM_LABELS[task]
            )

            for task in ["LID", "POS", "NER"]

        })

        self.mli_head = nn.Sequential(

            nn.Dropout(0.1),

            nn.Linear(hidden_size, hidden_size),

            nn.Tanh(),

            nn.Dropout(0.1),

            nn.Linear(hidden_size, 2)

        )

        for head in [
            self.token_heads,
            self.mli_head
        ]:

            for module in head.modules():

                if isinstance(module, nn.Linear):

                    nn.init.normal_(
                        module.weight,
                        mean=0.0,
                        std=encoder.config.initializer_range
                    )

                    nn.init.zeros_(module.bias)


    def forward(
        self,
        input_ids,
        attention_mask,
        task
    ):

        hidden = self.encoder(

            input_ids=input_ids,

            attention_mask=attention_mask,

            return_dict=True

        ).last_hidden_state

        if task == "MLI":

            return self.mli_head(
                hidden[:, 0, :]
            )

        return self.token_heads[task](
            self.dropout(hidden)
        )


def main():

    # ------------------------------------------
    # 1. Distributed environment
    # ------------------------------------------

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl"
    )

    rank = dist.get_rank()

    world_size = dist.get_world_size()

    device = torch.device(
        f"cuda:{local_rank}"
    )

    assert world_size == 2

    set_seed(SEED)

    print(

        f"Rank {rank} | "
        f"GPU: {torch.cuda.get_device_name(local_rank)}",

        flush=True

    )

    # ------------------------------------------
    # 2. Load existing tokenized datasets
    # ------------------------------------------

    matches = list(

        Path("/kaggle/input").rglob(
            "processed_20261129_150548"
        )

    )

    assert len(matches) == 1, matches

    data_dir = (
        matches[0] / "xlmr_tokenized"
    )

    tokenizer = AutoTokenizer.from_pretrained(

        str(data_dir / "tokenizer"),

        local_files_only=True

    )

    # ------------------------------------------
    # 3. Load shared model
    # ------------------------------------------

    encoder = AutoModel.from_pretrained(

        MODEL_NAME,

        revision=MODEL_REVISION,

        add_pooling_layer=False

    )

    encoder.gradient_checkpointing_enable(

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }

    )

    model = SharedMultitaskXLMR(
        encoder
    ).to(device)

    model = DDP(

        model,

        device_ids=[local_rank],

        output_device=local_rank,

        find_unused_parameters=True

    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=2e-5,

        weight_decay=0.01,

        foreach=False

    )

    scaler = torch.amp.GradScaler(

        "cuda",

        init_scale=1024.0

    )

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    # ------------------------------------------
    # 4. Test all four linguistic tasks
    # ------------------------------------------

    for task in TASKS:

        dataset = load_from_disk(

            str(data_dir / task)

        )["train"]

        if task == "MLI":

            collator = DataCollatorWithPadding(

                tokenizer=tokenizer,

                pad_to_multiple_of=8

            )

        else:

            collator = (
                DataCollatorForTokenClassification(

                    tokenizer=tokenizer,

                    pad_to_multiple_of=8,

                    label_pad_token_id=-100

                )

            )

        # GPU 0 receives examples 0 and 1.
        # GPU 1 receives examples 2 and 3.

        indices = [
            rank * 2,
            rank * 2 + 1
        ]

        samples = [

            {

                key: value

                for key, value in dataset[i].items()

                if key in [

                    "input_ids",
                    "attention_mask",
                    "labels"

                ]

            }

            for i in indices

        ]

        batch = collator(samples)

        batch = {

            key: value.to(device)

            for key, value in batch.items()

        }

        labels = batch["labels"]

        with torch.autocast(

            device_type="cuda",

            dtype=torch.float16

        ):

            logits = model(

                input_ids=batch["input_ids"],

                attention_mask=batch["attention_mask"],

                task=task

            )

            local_loss_sum = F.cross_entropy(

                logits.float().reshape(
                    -1,
                    NUM_LABELS[task]
                ),

                labels.reshape(-1),

                ignore_index=-100,

                reduction="sum"

            )

        global_valid_count = (

            labels != -100

        ).sum().detach()

        dist.all_reduce(

            global_valid_count,

            op=dist.ReduceOp.SUM

        )

        assert global_valid_count.item() > 0

        # DDP averages gradients across ranks.
        # Compensate for this averaging to obtain
        # the global mean supervised-item loss.

        loss = (

            local_loss_sum

            * world_size

            / global_valid_count

        )

        assert torch.isfinite(loss).item()

        scaler.scale(

            loss / len(TASKS)

        ).backward()

        global_loss_sum = (
            local_loss_sum.detach().clone()
        )

        dist.all_reduce(

            global_loss_sum,

            op=dist.ReduceOp.SUM

        )

        if rank == 0:

            print(

                f"{task} | "

                f"Global loss: "
                f"{(global_loss_sum / global_valid_count).item():.4f}"

                f" | Supervised items: "
                f"{global_valid_count.item()}"

                f" | Forward/backward: PASS",

                flush=True

            )

        del batch, labels, logits
        del loss, local_loss_sum

    # ------------------------------------------
    # 5. Test optimiser update
    # ------------------------------------------

    scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(

        model.parameters(),

        max_norm=1.0

    )

    old_scale = scaler.get_scale()

    scaler.step(optimizer)

    scaler.update()

    assert scaler.get_scale() >= old_scale, (
        "FP16 optimiser update was skipped."
    )

    assert len(optimizer.state) > 0

    optimizer.zero_grad(
        set_to_none=True
    )

    # ------------------------------------------
    # 6. Verify model synchronisation
    # ------------------------------------------

    probe = (

        model.module.mli_head[-1]

        .weight.detach().float()

    )

    reference = probe.clone()

    dist.broadcast(
        reference,
        src=0
    )

    assert torch.equal(
        probe,
        reference
    ), "GPU replicas are not synchronised."

    dist.barrier()

    if rank == 0:

        parameter_count = sum(

            p.numel()

            for p in model.module.parameters()

        )

        print("\n" + "=" * 60)

        print("DDP SMOKE TEST PASSED")

        print("GPUs:", world_size)

        print(
            "Model parameters:",
            f"{parameter_count:,}"
        )

        print(
            "Gradient norm:",
            grad_norm.item()
        )

        print("All four tasks: PASS")

        print("Optimiser update: PASS")

        print("GPU replica synchronisation: PASS")

        print("=" * 60, flush=True)

        # Produce a real checkpoint for the
        # upcoming large-file backup test.

        checkpoint_path = Path(

            "/kaggle/working/ddp_smoke_checkpoint.pt"

        )

        torch.save(

            {

                "purpose": "DDP smoke test only",

                "model_state_dict":
                    model.module.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scaler_state_dict":
                    scaler.state_dict()

            },

            checkpoint_path

        )

        print(

            "Smoke checkpoint size:",

            round(
                checkpoint_path.stat().st_size
                / 1024**3,
                3
            ),

            "GiB",

            flush=True

        )

    dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":

    main()