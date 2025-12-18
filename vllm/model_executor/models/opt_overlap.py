# coding=utf-8
# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/opt/modeling_opt.py
# Copyright 2023 The vLLM team.
# Copyright 2022 The Fairseq Authors and The HuggingFace Inc. team. All rights
# reserved.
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
"""Inference-only OPT model compatible with HuggingFace weights."""
from typing import Iterable, List, Optional, Tuple
# REMOVED: from pymemorial import TensorExporter

import torch
import gc
from torch import nn
from transformers import OPTConfig

from vllm.act_control import ActivationControl
from vllm.attention.backends.capture_xformers import *
from vllm.attention import Attention, AttentionMetadata
from vllm.config import CacheConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.linear_overlap import (
    ColumnParallelLinearOverlap,
    QKVParallelLinearOverlap,
    ReplicatedLinearOverlap,
    RowParallelLinearOverlap,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.sampler import Sampler
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.model_executor.capture_metadata import *
from vllm.sequence import SamplerOutput
from vllm.control import *
from vllm.kvcontrol import *
from vllm.timer import VTimer


class OPTLearnedPositionalEmbedding(nn.Embedding):

    def __init__(self, num_embeddings: int, embedding_dim: int):
        # OPT is set up so that if padding_idx is specified then offset the
        # embedding ids by 2 and adjust num_embeddings appropriately. Other
        # models don't have this hack
        self.offset = 2
        super().__init__(num_embeddings + self.offset, embedding_dim)

    def forward(self, positions: torch.Tensor):
        return super().forward(positions + self.offset)


class OPTOverlapAttention(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        tensor_model_parallel_world_size = get_tensor_model_parallel_world_size()
        total_num_heads = num_heads
        assert num_heads % tensor_model_parallel_world_size == 0
        self.num_heads = total_num_heads // tensor_model_parallel_world_size
        self.head_dim = embed_dim // total_num_heads
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinearOverlap(
            embed_dim,
            self.head_dim,
            total_num_heads,
            bias=bias,
            quant_config=quant_config,
        )
        self.out_proj = RowParallelLinearOverlap(
            embed_dim,
            embed_dim,
            bias=bias,
            quant_config=quant_config,
        )
        self.attn = Attention(
            self.num_heads, self.head_dim, scale=self.scaling, cache_config=cache_config
        )

    def forward(
        self,
        curr_layer: int,
        curr_mb_idx: int,
        comp_cycle: int,
        model_input: CaptureModelInput,
        hidden_states: torch.Tensor,
        act_ctrl: ActivationControl = None,
    ) -> torch.Tensor:
        ctrl = KVControl()
        const = CaptureConstant()
        wct = WorkerControl()

        nvtx_push_range(f"L{curr_layer}-B{curr_mb_idx}-QKV")
        qkv, _ = self.qkv_proj(
            hidden_states, curr_layer, forward_type=LinearForwardType.QKV
        )
        nvtx_pop_range()
        q, k, v = qkv.chunk(chunks=3, dim=-1)

        hct = HeteroControl()
        if const.flag_turn_on_host_kv_cache:
            # Proceed with store operation once act -> KV computation is complete.
            hct.events_qkv_done[comp_cycle % 2].record(hct.stream_compute)
            hct.events_qkv_done[comp_cycle % 2].wait(hct.stream_store)

        # NOTE: Since recompute tokens are attached, trim to :batch_size to keep only attn input.
        if (
            wct.after_profile
            and not ctrl.is_prefill
            and CaptureConstant().max_num_recompute_tokens is not None
        ):
            batch_size = model_input.micro_batches[curr_mb_idx].input_tokens.shape[0]
            q = q[:batch_size]
            k = k[:batch_size]
            v = v[:batch_size]

        ctrl = KVControl()
        if const.flag_turn_on_host_kv_cache:
            act_ctrl.store_kv_control.store(
                layer_idx=curr_layer,
                mb_idx=curr_mb_idx,
                cycle=comp_cycle,
                capture_memory=model_input.capture_memory,
                capture_metadata=model_input.micro_batches[
                    curr_mb_idx
                ].capture_metadata,
                k=k,
                v=v,
            )

        # NOTE: Start attention after recompute and r_kv -> recompute_buf caching is complete.

        # For further optimization, perform reshape and cache first,
        # and only block entry into paged_attn.
        nvtx_push_range(
            f"L{curr_layer}-B{curr_mb_idx}-wait-recompute-for-attn", color="yellow"
        )
        # hct.events_recompute_done[comp_cycle % 2].wait(hct.stream_forward)
        nvtx_pop_range()

        # NOTE: event_wait is in capture_xformers.py/forward().
        nvtx_push_range(f"L{curr_layer}-B{curr_mb_idx}-attn")

        attn_output = self.attn(
            q,
            k,
            v,
            kv_cache=None,
            attn_metadata=None,
            curr_layer=curr_layer,
            curr_mb_idx=curr_mb_idx,
            comp_cycle=comp_cycle,
            model_input=model_input,
        )
        nvtx_pop_range()

        # NOTE: For recompute modeling
        if (
            wct.after_profile
            and not ctrl.is_prefill
            and CaptureConstant().max_num_recompute_tokens is not None
        ):
            attn_output = torch.cat((attn_output, hidden_states[batch_size:]))

        # REMOVED: te = TensorExporter()
        # for validation
        curr_iter = ctrl.curr_iter

        # flag_tensor_save = (
        #     ctrl.capture_config.flag_validation
        #     and ctrl.capture_config.flag_tensor_save
        #     and wct.after_profile
        #     and curr_iter != 0
        # )
        flag_tensor_save = ctrl.flag_tensor_save(
            wct.after_profile, curr_iter, curr_layer
        )

        hct.events_attn_done[comp_cycle % 2].record(hct.stream_compute)

        # REMOVED: TensorExporter functionality disabled
        # if flag_tensor_save:
        #     te.add(
        #         attn_output, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-attn_output"
        #     )
        #
        #     if not ctrl.is_prefill:
        #         torch.cuda.synchronize()
        #         # te.add(qkv, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-qkv")
        #         # te.add(q, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-query")
        #         # te.add(k, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-key")
        #         # te.add(v, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-value")
        #         capture_memory = model_input.capture_memory
        #         res_value_cache = reconstruct_kvcache(
        #             capture_memory.gpu_kv_caches[curr_layer].tensor,
        #             capture_memory.gpu_kv_buf.tensor,
        #             None,
        #             model_input.micro_batches[curr_mb_idx].capture_metadata,
        #         )
        #         torch.cuda.synchronize()
        #         te.add(
        #             res_value_cache,
        #             f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-value_cache",
        #         )

        nvtx_push_range(f"L{curr_layer}-B{curr_mb_idx}-PROJ")
        output, _ = self.out_proj(
            attn_output, curr_layer, forward_type=LinearForwardType.PROJ
        )
        nvtx_pop_range()
        return output


class OPTOverlapDecoderLayer(nn.Module):

    def __init__(
        self,
        config: OPTConfig,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.self_attn = OPTOverlapAttention(
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            bias=config.enable_bias,
            cache_config=cache_config,
            quant_config=quant_config,
        )
        self.do_layer_norm_before = config.do_layer_norm_before

        self.self_attn_layer_norm = nn.LayerNorm(
            self.embed_dim, elementwise_affine=config.layer_norm_elementwise_affine
        )
        self.fc1 = ColumnParallelLinearOverlap(
            self.embed_dim,
            config.ffn_dim,
            bias=config.enable_bias,
            quant_config=quant_config,
        )
        self.activation_fn = get_act_fn(
            config.activation_function, quant_config, config.ffn_dim
        )
        self.fc2 = RowParallelLinearOverlap(
            config.ffn_dim,
            self.embed_dim,
            bias=config.enable_bias,
            quant_config=quant_config,
        )
        self.final_layer_norm = nn.LayerNorm(
            self.embed_dim, elementwise_affine=config.layer_norm_elementwise_affine
        )

    def forward(
        self,
        curr_layer: int,
        curr_mb_idx: int,
        comp_cycle: int,
        model_input: CaptureModelInput,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        act_ctrl: ActivationControl = None,
    ) -> torch.Tensor:

        ctrl = KVControl()
        wct = WorkerControl()
        hct = HeteroControl()
        # REMOVED: te = TensorExporter()
        curr_iter = ctrl.curr_iter
        # flag_tensor_save = (
        #     ctrl.capture_config.flag_validation
        #     and ctrl.capture_config.flag_tensor_save
        #     and wct.after_profile
        #     and curr_iter != 0
        # )
        flag_tensor_save = ctrl.flag_tensor_save(
            wct.after_profile, curr_iter, curr_layer
        )

        # REMOVED: TensorExporter functionality disabled
        # if flag_tensor_save:
        #     te.add(
        #         hidden_states, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-attn_input"
        #     )

        hidden_states = self.self_attn(
            curr_layer, curr_mb_idx, comp_cycle, model_input, hidden_states, act_ctrl
        )

        # REMOVED: TensorExporter functionality disabled
        # if flag_tensor_save:
        #     te.add(
        #         hidden_states, f"I{curr_iter}-L{curr_layer}-B{curr_mb_idx}-proj_output"
        #     )

        if len(residual.shape) != 2:
            residual = residual.view(-1, self.embed_dim)
        hidden_states = residual + hidden_states
        # 350m applies layer norm AFTER attention
        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # Fully Connected
        residual = hidden_states
        # 125m, 1.7B, ..., 175B applies layer norm BEFORE attention
        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        nvtx_push_range(f"L{curr_layer}-B{curr_mb_idx}-FFN")
        hidden_states, _ = self.fc1(
            hidden_states, curr_layer, forward_type=LinearForwardType.GATE_UP
        )
        hidden_states = self.activation_fn(hidden_states)
        hidden_states, _ = self.fc2(
            hidden_states, curr_layer, forward_type=LinearForwardType.DOWN
        )

        hidden_states = residual + hidden_states
        # 350m applies layer norm AFTER attention
        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        nvtx_pop_range()

        return hidden_states


class OPTOverlapDecoder(nn.Module):

    def __init__(
        self,
        config: OPTConfig,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.config = config
        self.act_ctrl = ActivationControl(
            KVControl().cache_config.block_size,
            KVControl().capture_config.flag_compression,
        )

        self.padding_idx = config.pad_token_id
        self.max_target_positions = config.max_position_embeddings
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.word_embed_proj_dim,
        )
        # Positional embeddings are replicated (not sharded).
        self.embed_positions = OPTLearnedPositionalEmbedding(
            config.max_position_embeddings, config.hidden_size
        )

        if config.word_embed_proj_dim != config.hidden_size:
            self.project_in = ReplicatedLinearOverlap(
                config.word_embed_proj_dim,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
            )
        else:
            self.project_in = None

        if config.word_embed_proj_dim != config.hidden_size:
            self.project_out = ReplicatedLinearOverlap(
                config.hidden_size,
                config.word_embed_proj_dim,
                bias=False,
                quant_config=quant_config,
            )
        else:
            self.project_out = None

        # Note that the only purpose of `config._remove_final_layer_norm` is to
        # keep backward compatibility with checkpoints that have been fine-tuned
        # before transformers v4.20.1
        # see https://github.com/facebookresearch/metaseq/pull/164
        if config.do_layer_norm_before and not config._remove_final_layer_norm:
            self.final_layer_norm = nn.LayerNorm(
                config.hidden_size,
                elementwise_affine=config.layer_norm_elementwise_affine,
            )
        else:
            self.final_layer_norm = None

        self.layers = nn.ModuleList(
            [
                OPTOverlapDecoderLayer(config, cache_config, quant_config)
                for _ in range(config.num_hidden_layers)
            ]
        )

    def forward(self, model_input: CaptureModelInput) -> torch.Tensor:
        ctrl = KVControl()
        wct = WorkerControl()
        hct = HeteroControl()
        const = CaptureConstant()

        mb_hidden_states: list[torch.Tensor] = []
        micro_batches = model_input.micro_batches

        # REMOVED: te = TensorExporter()
        curr_iter = ctrl.curr_iter
        is_prefill = micro_batches[0].capture_metadata.req.is_prefill
        flag_tensor_save = ctrl.flag_tensor_save(wct.after_profile, curr_iter, 0)

        # NOTE: T_load(wegiht) profile
        # for rate in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        #     torch.cuda.synchronize()

        #     with VTimer() as t:
        #         hct.load_weight(
        #             layer_id=0,
        #             num_micro_batches=len(micro_batches),
        #             curr_micro_batch=0,
        #             profile_step_rate=rate,
        #         )
        #         torch.cuda.synchronize()

        #     print(f"load_wgt,66b,no,{rate:.2f},{t.to_ms(float):.2f}")

        # NOTE: Perform layer 0 loading and embedding simultaneously
        for j, micro_batch in enumerate(micro_batches):
            hct.load_weight(
                layer_id=0, num_micro_batches=len(micro_batches), curr_micro_batch=j
            )

            # REMOVED: TensorExporter functionality disabled
            # if flag_tensor_save:
            #     te.add(micro_batch.input_tokens, f"I{curr_iter}-L0-B{j}-input_tokens")
            #     te.add(
            #         micro_batch.capture_metadata,
            #         f"I{curr_iter}-L0-B{j}-capture_metadata",
            #     )

            input_tokens = micro_batch.input_tokens
            input_positions = micro_batch.input_positions
            if not is_prefill and const.max_num_recompute_tokens is not None:
                num_load_host_tokens = (
                    micro_batch.capture_metadata.load.num_load_host_kv_tokens
                )
                max_num_recompute_tokens = const.max_num_recompute_tokens
                num_recompute_tokens = min(
                    num_load_host_tokens, max_num_recompute_tokens
                )
                # print(f"num_load_host_tokens: {num_load_host_tokens}")
                # print(f"max_num_recompute_tokens: {max_num_recompute_tokens}")
                # print(f"num_recompute_tokens: {num_recompute_tokens}")
                input_tokens = torch.cat(
                    (
                        input_tokens,
                        torch.tensor(
                            [10 for _ in range(num_recompute_tokens)],
                            dtype=input_tokens.dtype,
                            device=input_tokens.device,
                        ),
                    )
                )
                input_positions = torch.cat(
                    (
                        input_positions,
                        torch.tensor(
                            [10 for _ in range(num_recompute_tokens)],
                            dtype=input_positions.dtype,
                            device=input_positions.device,
                        ),
                    )
                )

            input_embeds = self.embed_tokens(input_tokens)
            pos_embeds = self.embed_positions(input_positions)
            if self.project_in is not None:
                input_embeds, _ = self.project_in(input_embeds)
            hidden_states = input_embeds + pos_embeds
            # print(f"hidden_states: {hidden_states.shape}")
            mb_hidden_states.append(hidden_states)
        torch.cuda.synchronize()

        turn_on_icache = const.flag_turn_on_icache
        after_profile = wct.after_profile

        num_layers = len(self.layers)
        num_micro_batches = len(micro_batches)

        self.act_ctrl.reset()
        self.act_ctrl.create(num_micro_batches, is_prefill=is_prefill)

        num_pipes = 2

        cycle = 0
        residuals = [None, None, None]

        cycle_limit = num_layers * num_micro_batches

        # NOTE: Layer 0 weight is already loaded.
        while cycle < cycle_limit:
            if is_prefill:
                do_pcie = True
                do_comp = True
                cycle = cycle
                # Layer 0 is already loaded.
                layer_idx = cycle // num_micro_batches
                mb_idx = cycle % num_micro_batches
            else:
                if cycle < cycle_limit:
                    do_pcie = True
                    do_comp = True
                    layer_idx = cycle // num_micro_batches
                    mb_idx = cycle % num_micro_batches
                else:
                    do_pcie = False
                    do_comp = False
                    layer_idx = -1
                    mb_idx = -1

            ## HPCA profiling code ##
            # if cycle == 15 and ctrl.curr_iter == 1:
            #     import torchvision.models as models
            #     from torch.profiler import profile, record_function, ProfilerActivity

            #     # Create a Profiler object
            #     prof = profile(
            #         activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            #         with_stack=True,
            #     )

            #     # Start the profiler
            #     prof.start()

            #     # Record the function for profiling
            #     record = record_function("model_inference")
            #     record.__enter__()  # Manually enter the context for record_function
            # elif cycle == 17 and ctrl.curr_iter == 1:
            #     # Manually exit the context for record_function
            #     record.__exit__(None, None, None)

            #     # Stop the profiler
            #     prof.stop()

            #     prof.export_chrome_trace(
            #         "/mnt/codes/capture.code/capture/scripts/exp7-util/trace-capture.json"
            #     )
            ## end ##

            # load act
            # Currently only done when turn_on_icache is enabled, but for comparison with vllm,
            # KV cache should also be stored on host.
            # Also need measures to reduce kernel call overhead.
            nvtx_push_range(
                f"L{layer_idx}-B{mb_idx}-wait-recompute-for-act-load",
                color="yellow",
            )
            hct.events_recompute_done[cycle % num_pipes].wait(hct.stream_pcie)
            nvtx_pop_range()
            if after_profile and do_pcie and not is_prefill:
                self.act_ctrl.load_act_control.load(
                    layer_idx=layer_idx,
                    mb_idx=mb_idx,
                    cycle=cycle,
                    capture_memory=model_input.capture_memory,
                    capture_metadata=micro_batches[mb_idx].capture_metadata,
                )
                hct.events_act_loaded[cycle % num_pipes].record(hct.stream_pcie)

                self.act_ctrl.load_kv_control.load(
                    layer_idx=layer_idx,
                    mb_idx=mb_idx,
                    cycle=cycle,
                    capture_memory=model_input.capture_memory,
                    capture_metadata=micro_batches[mb_idx].capture_metadata,
                )
                hct.events_kv_loaded[cycle % num_pipes].record(hct.stream_pcie)

            # store act
            # Store is possible only after forward of previous layer of the micro batch completes
            # If icache is off, store is done inside attn.
            if const.flag_turn_on_icache:
                nvtx_push_range(
                    f"L{layer_idx}-B{mb_idx}-wait-forward-for-layer-norm",
                    color="yellow",
                )
                for i in range(num_micro_batches):
                    hct.events_forward_done[(layer_idx - 1) % 2][i].wait(
                        hct.stream_compute
                    )
                nvtx_pop_range()

            # torch.cuda.synchronize()

            # with torch.cuda.stream(hct.stream_act_store):
            if is_prefill:
                # residual_idx = 0
                residual_idx = cycle % num_pipes
            else:
                residual_idx = cycle % num_pipes
            residuals[residual_idx] = mb_hidden_states[mb_idx].clone()

            # torch.cuda.synchronize()

            nvtx_push_range(f"L{layer_idx}-B{mb_idx}-layer_norm")
            if self.layers[layer_idx].do_layer_norm_before:
                mb_hidden_states[mb_idx] = self.layers[layer_idx].self_attn_layer_norm(
                    mb_hidden_states[mb_idx]
                )
            nvtx_pop_range()
            hct.events_layer_norm_done[cycle % num_pipes].record(hct.stream_compute)

            # torch.cuda.synchronize()

            hct.events_layer_norm_done[cycle % num_pipes].wait(hct.stream_store)

            # store act
            if after_profile and do_pcie and turn_on_icache:
                self.act_ctrl.store_act_control.store(
                    layer_idx=layer_idx,
                    mb_idx=mb_idx,
                    cycle=cycle,
                    capture_memory=model_input.capture_memory,
                    capture_metadata=micro_batches[mb_idx].capture_metadata,
                    act=mb_hidden_states[mb_idx],
                )

            # load wgt
            # Strictly speaking, load_weight also needs sync, but let's try it first.
            nvtx_push_range(
                f"L{layer_idx + 1}-B{mb_idx}-wait-forward-for-wgt-load",
                color="yellow",
            )
            # Need to check carefully since there might be no forward in the last batch when this runs
            for i in range(num_micro_batches):
                hct.events_forward_done[(layer_idx + 1) % 2][i].wait(hct.stream_pcie)
            nvtx_pop_range()

            if do_pcie and (layer_idx + 1) < num_layers:
                hct.load_weight(layer_idx + 1, num_micro_batches, mb_idx)
                # Load weights at once
                # if pcie_mb_idx == 0:
                #     for i in range(num_micro_batches):
                #         hct.load_weight(pcie_layer_idx + 1, num_micro_batches, i)

            # NOTE: For synchronization, perform record inside store_act.
            # hct.events_act_stored[pcie_mb_idx].record(hct.stream_act_store)
            # hct.events_act_stored[pcie_cycle % 2].record(hct.stream_act_store)

            ### recompute start ###
            # nvtx_push_range(
            #     f"L{layer_idx}-B{mb_idx}-wait-act-load-for-recompute",
            #     color="yellow",
            # )
            # hct.events_act_loaded[cycle % num_pipes].wait(hct.stream_compute)
            # nvtx_pop_range()

            nvtx_push_range(
                f"L{layer_idx}-B{mb_idx}-wait-wgt-qkv-load-for-recompute",
                color="yellow",
            )
            hct.events_wgt_qkv_loaded[layer_idx % 2].wait(hct.stream_compute)
            nvtx_pop_range()

            # After recompute_buf is fully used in attn of previous cycle, recompute_buf can be used again.
            nvtx_push_range(f"L{layer_idx}-B{mb_idx}-wait-attn-for-recompute")
            hct.events_attn_done[(cycle - 1) % 2].wait(hct.stream_compute)
            nvtx_pop_range()

            if after_profile and do_comp and not is_prefill:
                # recompute
                self.recompute(
                    cycle,
                    layer_idx,
                    mb_idx,
                    capture_memory=model_input.capture_memory,
                    capture_metadata=micro_batches[mb_idx].capture_metadata,
                )

            # torch.cuda.synchronize()

            hct.events_recompute_done[cycle % num_pipes].record(hct.stream_compute)
            ### recompute end ###

            # forward is possible only after act_store of the micro batch completes.
            if turn_on_icache:
                # Only wait for mb_hidden_states to be transferred to host when using icache.
                nvtx_push_range(
                    f"L{layer_idx}-B{mb_idx}-wait-act-store-for-forward",
                    color="yellow",
                )
                # hct.events_act_stored[comp_mb_idx].wait(hct.stream_forward)
                hct.events_hidden_states_ready.wait(hct.stream_compute)
                nvtx_pop_range()

            nvtx_push_range(
                f"L{layer_idx}-B{mb_idx}-wait-wgt-load-for-forward",
                color="yellow",
            )
            hct.events_wgt_loaded[layer_idx % 2].wait(hct.stream_compute)
            nvtx_pop_range()

            # forward

            if is_prefill:
                # residual_idx = 0
                residual_idx = cycle % num_pipes

            else:
                residual_idx = cycle % num_pipes

            # if not turn_on_icache:
            #     # When using host_kv, get KV from act_buf.
            #     model_input.recompute_bufs = [
            #         model_input.act_bufs[comp_cycle % num_pipes]
            #     ]

            # torch.cuda.synchronize()

            # NOTE: forward profiling
            # if not is_prefill:
            #     torch.cuda.synchronize()
            #     with VTimer() as t:
            #         mb_hidden_states[mb_idx] = self.layers[layer_idx](
            #             layer_idx,
            #             mb_idx,
            #             cycle,
            #             model_input,
            #             mb_hidden_states[mb_idx],
            #             residuals[residual_idx],
            #             self.act_ctrl,
            #         )
            #         hct.events_forward_done[layer_idx % 2][mb_idx].record(
            #             hct.stream_forward
            #         )
            #         torch.cuda.synchronize()
            #     print(f"forward,6.7b,no,{const.max_batch_size},{t.to_ms(float):.2f}")
            #     # exit(-1)

            mb_hidden_states[mb_idx] = self.layers[layer_idx](
                layer_idx,
                mb_idx,
                cycle,
                model_input,
                mb_hidden_states[mb_idx],
                residuals[residual_idx],
                self.act_ctrl,
            )
            hct.events_forward_done[layer_idx % 2][mb_idx].record(hct.stream_forward)

            cycle += 1

        for j in range(len(micro_batches)):
            if self.final_layer_norm is not None:
                mb_hidden_states[j] = self.final_layer_norm(mb_hidden_states[j])
            if self.project_out is not None:
                mb_hidden_states[j], _ = self.project_out(mb_hidden_states[j])

        for i in range(2):
            if hct.worker_act_store_futures[i] is not None:
                hct.worker_act_store_futures[i].result()

        torch.cuda.synchronize()

        # REMOVED: TensorExporter functionality disabled
        # if flag_tensor_save:
        #     for i in range(len(micro_batches)):
        #         te.add(
        #             mb_hidden_states[i],
        #             f"I{curr_iter}-L{KVControl().model_config.get_num_layers(KVControl().parallel_config)}-B{i}-output",
        #         )

        return mb_hidden_states

    def recompute(
        self,
        cycle,
        layer_idx: int,
        mb_idx: int,
        capture_memory: CaptureMemory,
        capture_metadata: CaptureMetadata,
    ):
        hct = HeteroControl()
        const = CaptureConstant()
        flag_turn_on_icache = const.flag_turn_on_icache
        flag_turn_on_host_kv_cache = const.flag_turn_on_host_kv_cache
        num_load_blocks = capture_metadata.load.num_load_blocks
        num_load_act_blocks = capture_metadata.load.num_load_act_blocks
        num_load_host_kv_blocks = capture_metadata.load.num_load_host_kv_blocks
        if num_load_blocks == 0:
            return

        block_size = const.block_size
        hidden_size = const.hidden_size
        num_heads = const.num_heads
        head_dim = const.head_dim

        gpu_load_act_buf = capture_memory.get_gpu_load_act_buf(cycle).tensor
        gpu_load_kv_buf = capture_memory.get_gpu_load_kv_buf(cycle).tensor
        kv_buf = capture_memory.get_kv_buf().tensor

        # Need to zero out because recompute buf is used in block units?
        # Need to verify if zeroing is necessary.
        recompute_key_buf, recompute_value_buf = PagedAttention.split_kv_cache(
            kv_buf, num_heads, head_dim
        )

        recompute_key_buf[:] = 0
        recompute_value_buf[:] = 0

        if flag_turn_on_icache and num_load_act_blocks > 0:
            nvtx_push_range(
                f"L{layer_idx}-B{mb_idx}-wait-act-load-for-recompute",
                color="yellow",
            )
            hct.events_act_loaded[cycle % 2].wait(hct.stream_compute)
            nvtx_pop_range()

            gpu_load_act_buf = gpu_load_act_buf.view(-1, block_size, hidden_size)
            qkv_proj = self.layers[layer_idx].self_attn.qkv_proj

            # NOTE: original recompute (comment out when profiling)
            nvtx_push_range(f"L{layer_idx}-B{mb_idx}-recompute")

            r_kv, _ = qkv_proj(
                gpu_load_act_buf[:num_load_act_blocks],
                layer_idx,
                forward_type=LinearForwardType.KV,
            )
            nvtx_pop_range()

            r_k, r_v = r_kv.split([hidden_size, hidden_size], dim=-1)

            nvtx_push_range(f"L{layer_idx}-B{mb_idx}-cache_recomputed_kv")

            r_k = r_k.view(-1, num_heads, head_dim)
            r_v = r_v.view(-1, num_heads, head_dim)

            assert capture_metadata.load.kv_buf_load_act_slot_mapping.shape[0] == (
                block_size * num_load_act_blocks
            ), "Input shape of reshape_and_caching kernel does not match the number of recompute blocks."
            PagedAttention.write_to_paged_cache(
                r_k,
                r_v,
                recompute_key_buf,
                recompute_value_buf,
                capture_metadata.load.kv_buf_load_act_slot_mapping,
                "auto",
                kv_scale=1.0,
            )

            nvtx_pop_range()

            # NOTE: recompute profile
            # torch.cuda.synchronize()
            # for num_load_act_blocks in range(1, const.max_num_load_act_tokens // 16):
            #     # Clear GPU cache
            #     # torch.cuda.empty_cache()

            #     # Invoke Python garbage collection
            #     # gc.collect()
            #     with VTimer() as t:
            #         nvtx_push_range(f"L{layer_idx}-B{mb_idx}-recompute")

            #         r_kv, _ = qkv_proj(
            #             gpu_load_act_buf[:num_load_act_blocks],
            #             layer_idx,
            #             forward_type=LinearForwardType.KV,
            #         )
            #         nvtx_pop_range()

            #         r_k, r_v = r_kv.split([hidden_size, hidden_size], dim=-1)

            #         nvtx_push_range(f"L{layer_idx}-B{mb_idx}-cache_recomputed_kv")

            #         r_k = r_k.view(-1, num_heads, head_dim)
            #         r_v = r_v.view(-1, num_heads, head_dim)

            #         PagedAttention.write_to_paged_cache(
            #             r_k,
            #             r_v,
            #             recompute_key_buf,
            #             recompute_value_buf,
            #             capture_metadata.load.kv_buf_load_act_slot_mapping,
            #             "auto",
            #             kv_scale=1.0,
            #         )

            #         torch.cuda.synchronize()
            #         nvtx_pop_range()
            #     print(f"recompute,{num_load_act_blocks},{t.to_ms(float):.4f}")
            # exit(-1)

        if flag_turn_on_host_kv_cache and num_load_host_kv_blocks > 0:
            nvtx_push_range(
                f"L{layer_idx}-B{mb_idx}-wait-kv-load-for-recompute",
                color="yellow",
            )
            hct.events_kv_loaded[cycle % 2].wait(hct.stream_compute)
            nvtx_pop_range()

            gpu_load_kv_buf = gpu_load_kv_buf.view(2, -1, block_size, hidden_size)

            nvtx_push_range(f"L{layer_idx}-B{mb_idx}-cache_loaded_kv")

            r_k = gpu_load_kv_buf[0][:num_load_host_kv_blocks].view(
                -1, num_heads, head_dim
            )
            r_v = gpu_load_kv_buf[1][:num_load_host_kv_blocks].view(
                -1, num_heads, head_dim
            )

            # 1
            # recompute_key_buf, recompute_value_buf = PagedAttention.split_kv_cache(
            #     recompute_buf, num_heads, head_dim
            # )

            # 2
            # recompute_key_buf = kv_buf[0]
            # recompute_value_buf = kv_buf[1]

            # x = 16 // recompute_key_buf.element_size()
            # num_blocks = recompute_key_buf.shape[0]

            # recompute_key_buf = recompute_key_buf.view(
            #     num_blocks, num_heads, head_dim // x, -1, x
            # )
            # recompute_value_buf = recompute_value_buf.view(
            #     num_blocks, num_heads, head_dim, -1
            # )

            assert capture_metadata.load.kv_buf_load_kv_slot_mapping.shape[0] == (
                block_size * num_load_host_kv_blocks
            ), "Input shape of reshape_and_caching kernel does not match the number of recompute blocks."
            PagedAttention.write_to_paged_cache(
                r_k,
                r_v,
                recompute_key_buf,
                recompute_value_buf,
                capture_metadata.load.kv_buf_load_kv_slot_mapping,
                "auto",
                kv_scale=1.0,
            )

            nvtx_pop_range()


class OPTOverlapModel(nn.Module):

    def __init__(
        self,
        config: OPTConfig,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.decoder = OPTOverlapDecoder(config, cache_config, quant_config)

    def forward(self, model_input: CaptureModelInput) -> list[torch.Tensor]:
        # NOTE: Load layer 0 in pre-layer processing stage.
        mb_hidden_states = self.decoder(model_input)

        return mb_hidden_states


class OPTOverlapForCausalLM(nn.Module):

    def __init__(
        self,
        config,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = OPTOverlapModel(config, cache_config, quant_config)
        self.lm_head_weight = self.model.decoder.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.sampler = Sampler()

    def forward(
        self,
        model_input: CaptureModelInput,
    ) -> torch.Tensor:
        # if KVControl().curr_iter == 1:
        #     import torchvision.models as models
        #     from torch.profiler import profile, record_function, ProfilerActivity

        #     with profile(
        #         activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        #         with_stack=True,
        #     ) as prof:
        #         hidden_states = self.model(model_input)
        #     prof.export_chrome_trace(
        #         "/mnt/codes/capture.code/capture/scripts/exp7-util/trace-capture.json"
        #     )

        hidden_states = self.model(model_input)
        return hidden_states

    def compute_logits(
        self, hidden_states: torch.Tensor, sampling_metadata: SamplingMetadata
    ) -> torch.Tensor:
        logits = self.logits_processor(
            self.lm_head_weight, hidden_states, sampling_metadata
        )
        return logits

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[SamplerOutput]:
        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in weights:
            if "lm_head.weight" in name:
                continue
            if name.startswith("decoder."):
                name = "model." + name

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)

    def init_weight_table(
        self,
        params_dict: dict,
        flag_all_weight_on_host: bool,
        flag_init_weight_on_gpu: bool,
    ):
        hct = HeteroControl()

        assert hct.params is not None
        if flag_all_weight_on_host:
            tensor_type = HeteroTensorType.WGT_CPU

        else:
            if flag_init_weight_on_gpu:
                tensor_type = HeteroTensorType.WGT_GPU
            else:
                # If flag_all_weight_on_host=False but init is not done on GPU,
                # it's mixed weight.
                tensor_type = HeteroTensorType.WGT_MIXED

        layer_idx = 0
        for name, param in params_dict:
            wgt_table = hct.params[layer_idx]

            if "qkv_proj.weight" in name:
                wgt_table.w_qkv = HeteroModelWeight(
                    "w_qkv", layer_idx, tensor_type, param.data, param=param
                )

            elif "qkv_proj.bias" in name:
                wgt_table.b_qkv = HeteroModelWeight(
                    "b_qkv", layer_idx, tensor_type, param.data, param=param
                )

            elif "out_proj.weight" in name:
                wgt_table.w_o = HeteroModelWeight(
                    "w_o", layer_idx, tensor_type, param.data, param=param
                )

            elif "out_proj.bias" in name:
                wgt_table.b_o = HeteroModelWeight(
                    "b_o", layer_idx, tensor_type, param.data, param=param
                )

            elif "fc1.weight" in name:
                wgt_table.w_gate_up = HeteroModelWeight(
                    "w_gate_up", layer_idx, tensor_type, param.data, param=param
                )

            elif "fc1.bias" in name:
                wgt_table.b_gate_up = HeteroModelWeight(
                    "b_gate_up", layer_idx, tensor_type, param.data, param=param
                )

            elif "fc2.weight" in name:
                wgt_table.w_down = HeteroModelWeight(
                    "w_down", layer_idx, tensor_type, param.data, param=param
                )

            elif "fc2.bias" in name:
                wgt_table.b_down = HeteroModelWeight(
                    "b_down", layer_idx, tensor_type, param.data, param=param
                )
                layer_idx += 1

                if len(hct.params) <= layer_idx:
                    # params_dict[name] = None
                    break

            # params_dict[name] = None

        gc.collect()
