# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Parity of the Megatron engine with and without ``overlap_moe_expert_parallel_comm``.

With overlap on, Megatron trains on the combined 1F1B schedule, which builds each micro-batch's
forward from the schedule plan returned by ``forward_step(..., return_schedule_plan=True)``.
The test trains one step of a tiny random MoE model (EP=2, alltoall dispatcher, fused kernels,
several micro-batches per rank) once per setting, each in fresh processes, and compares the
training log-probs, losses, grad norm and the log-probs after the optimizer step.

Launch (2 GPUs): ``pytest -svv tests/special_distributed/test_megatron_moe_a2a_overlap.py``
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("megatron.core")

from verl import DataProto  # noqa: E402
from verl.trainer.config import CheckpointConfig  # noqa: E402
from verl.utils.tensor import tensordict_utils as tu  # noqa: E402
from verl.utils.tensor.model import compute_position_id_with_mask, create_random_mask  # noqa: E402
from verl.utils.tensor.padding import left_right_2_no_padding  # noqa: E402
from verl.workers.config import HFModelConfig, McoreEngineConfig, McoreOptimizerConfig  # noqa: E402

_WORLD_SIZE = 2  # EP=2 x DP=2 (TP=PP=CP=1)
_VOCAB_SIZE = 512
_SAMPLES_PER_RANK = 4  # micro_batch_size_per_gpu=1 -> 4 micro-batches, so forward/backward actually interleave
_SEQ_LEN = 64

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < _WORLD_SIZE, reason=f"requires {_WORLD_SIZE} GPUs")


def _create_tiny_moe_model(path):
    from tokenizers import Tokenizer, models
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3MoeConfig

    config = Qwen3MoeConfig(
        vocab_size=_VOCAB_SIZE,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    vocab = {f"t{i}": i for i in range(_VOCAB_SIZE)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="t0")), pad_token="t0", eos_token="t1"
    )
    tokenizer.save_pretrained(path)


def _make_batch(rank):
    generator = torch.Generator().manual_seed(rank)
    input_ids = torch.randint(0, _VOCAB_SIZE, (_SAMPLES_PER_RANK, _SEQ_LEN), generator=generator)
    torch.manual_seed(rank)  # create_random_mask draws from the global generator
    attention_mask = create_random_mask(
        input_ids=input_ids, max_ratio_of_valid_token=0.8, max_ratio_of_left_padding=0.2, min_ratio_of_valid_token=0.6
    )
    response_length = _SEQ_LEN // 2
    data = DataProto.from_single_dict(
        {
            "input_ids": input_ids,
            "prompts": input_ids[:, :-response_length],
            "responses": input_ids[:, -response_length:],
            "attention_mask": attention_mask,
            "position_ids": compute_position_id_with_mask(attention_mask),
            "response_mask": attention_mask[:, -response_length:],
        },
        meta_info={"temperature": 1.0},
    )
    data_td = left_right_2_no_padding(data.to_tensordict())
    tu.assign_non_tensor(
        data_td,
        global_batch_size=_SAMPLES_PER_RANK * _WORLD_SIZE,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=True,
    )
    return data_td


def _mean_nll_loss(model_output, data, dp_group=None):
    return -model_output["log_probs"].values().mean(), {}


def _worker(rank, rendezvous_file, model_path, overlap, out_dir):
    from verl.workers.engine import EngineRegistry

    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", init_method=f"file://{rendezvous_file}", rank=rank, world_size=_WORLD_SIZE)

    engine_config = McoreEngineConfig(
        forward_only=False,
        use_mbridge=True,
        expert_model_parallel_size=_WORLD_SIZE,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=True,
        use_remove_padding=True,
        override_transformer_config={"overlap_moe_expert_parallel_comm": overlap},
    )
    engine = EngineRegistry.new(
        model_type="language_model",
        backend="megatron",
        model_config=HFModelConfig(path=model_path, use_remove_padding=True, use_fused_kernels=True),
        engine_config=engine_config,
        optimizer_config=McoreOptimizerConfig(lr=1e-3, lr_decay_steps=10),
        checkpoint_config=CheckpointConfig(),
    )
    engine.initialize()
    assert engine.tf_config.overlap_moe_expert_parallel_comm is overlap

    plan_requests = []
    forward_step = engine.forward_step

    def recording_forward_step(*args, return_schedule_plan=False, **kwargs):
        plan_requests.append(return_schedule_plan)
        return forward_step(*args, return_schedule_plan=return_schedule_plan, **kwargs)

    engine.forward_step = recording_forward_step  # forward_backward_batch binds self.forward_step per call

    with engine.train_mode():
        train_output = engine.train_batch(_make_batch(rank), _mean_nll_loss)
    train_plan_requests, plan_requests[:] = list(plan_requests), []
    with engine.eval_mode():
        eval_output = engine.infer_batch(_make_batch(rank))

    torch.save(
        {
            "train_plan_requests": train_plan_requests,
            "eval_plan_requests": list(plan_requests),
            "train_log_probs": train_output["model_output"]["log_probs"].values().float().cpu(),
            "losses": torch.tensor(train_output["loss"], dtype=torch.float64),
            "grad_norm": float(train_output["metrics"]["grad_norm"]),
            "eval_log_probs": eval_output["model_output"]["log_probs"].values().float().cpu(),
        },
        os.path.join(out_dir, f"overlap{int(overlap)}_rank{rank}.pt"),
    )
    dist.barrier()
    dist.destroy_process_group()


def _train_one_step(tmp_path, model_path, overlap):
    rendezvous_file = str(tmp_path / f"rdzv_overlap{int(overlap)}")
    mp.spawn(_worker, args=(rendezvous_file, model_path, overlap, str(tmp_path)), nprocs=_WORLD_SIZE, join=True)
    return [torch.load(tmp_path / f"overlap{int(overlap)}_rank{rank}.pt") for rank in range(_WORLD_SIZE)]


def test_moe_a2a_overlap_matches_the_default_schedule(tmp_path):
    model_path = str(tmp_path / "tiny_moe")
    _create_tiny_moe_model(model_path)

    baseline = _train_one_step(tmp_path, model_path, overlap=False)
    overlapped = _train_one_step(tmp_path, model_path, overlap=True)

    for rank, (base, over) in enumerate(zip(baseline, overlapped, strict=True)):
        eval_diff = (over["eval_log_probs"] - base["eval_log_probs"]).abs().max().item()
        print(f"rank {rank}: grad_norm {base['grad_norm']!r} vs {over['grad_norm']!r}, max |eval diff| {eval_diff:.3e}")
        # the overlap run trained on the schedule plan; inference and the baseline never ask for it
        assert over["train_plan_requests"] == [True] * _SAMPLES_PER_RANK, rank
        assert base["train_plan_requests"] == [False] * _SAMPLES_PER_RANK, rank
        assert not any(base["eval_plan_requests"]) and not any(over["eval_plan_requests"])

        # Overlap reorders when each micro-batch's layers run, not what they compute: the forward of a
        # micro-batch reads the same weights with the same kernels, so log-probs and losses match bitwise.
        torch.testing.assert_close(over["train_log_probs"], base["train_log_probs"], atol=0, rtol=0)
        torch.testing.assert_close(over["losses"], base["losses"], atol=0, rtol=0)
        # The backward runs the same kernels, but split into data- and weight-gradient parts on other
        # streams; allow bf16 reduction-order noise in the gradient and in the updated weights.
        assert over["grad_norm"] == pytest.approx(base["grad_norm"], rel=1e-3), rank
        assert not torch.equal(base["eval_log_probs"], base["train_log_probs"]), "the optimizer step changed nothing"
        torch.testing.assert_close(over["eval_log_probs"], base["eval_log_probs"], atol=1e-3, rtol=1e-3)
