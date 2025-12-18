from typing import Literal, Optional
import math

from xformers.ops.fmha.attn_bias import (
    AttentionBias,
)
from collections import namedtuple

from vllm.config import ParallelConfig
from vllm.sequence import SequenceGroupMetadata
from vllm.utils import CacheLevel, make_tensor_with_pad
from vllm.core.block.capture_block import *
from vllm.core.capture_sparse_block_manager import *
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.capture_memory import *


_PAD_SLOT_ID = -1


@dataclass
class CaptureMicroBatch:
    input_tokens: torch.Tensor
    input_positions: torch.Tensor
    capture_metadata: "CaptureMetadata"
    sampling_metadata: SamplingMetadata


@dataclass
class CaptureModelInput:
    micro_batches: list[CaptureMicroBatch]
    capture_memory: CaptureMemory

    def gpu_kv_cache(self, layer_idx: int):
        return self.capture_memory.gpu_kv_caches[layer_idx]

    def gpu_act_cache(self, layer_idx: int):
        return self.capture_memory.gpu_act_caches[layer_idx]

    def host_kv_cache(self, layer_idx: int):
        return self.capture_memory.host_kv_caches[layer_idx]

    def host_act_cache(self, layer_idx: int):
        return self.capture_memory.host_act_caches[layer_idx]

    def gpu_load_buf(self, idx):
        return self.capture_memory.gpu_load_bufs[idx]

    def gpu_store_buf(self, idx):
        return self.capture_memory.gpu_store_bufs[idx]

    def host_store_buf(self, idx):
        return self.capture_memory.host_store_bufs[idx]

    def gpu_kv_buf(self):
        return self.capture_memory.gpu_kv_buf


class IndirectCacheInsertMetadata:
    """Metadata for caching input sequences."""

    def __init__(
        self, batch_idx: int, request_id: int, sid: int, start_token_idx: int = 0
    ):
        self.batch_idx = batch_idx  # recompute batch_idx (indirect batch index)
        self.request_id = request_id
        self.sid = sid
        self.gpu_num_tokens = 0
        # NOTE: token_indices here means the n-th token starting from 0.
        # Since vllm 0.4.2, tokens enter hidden_states without padding,
        # so we need to add cumulative seq_len + token_indices to find
        # the token position in hidden_states.
        self.gpu_token_indices = []  # [physical_token_numbers]
        self.gpu_physical_block_numbers: list[int] = []
        self.gpu_block_offsets = []
        self.start_token_idx = (
            start_token_idx  # token start idx for this insert within hidden_states
        )

        self.host_num_tokens = 0
        self.host_token_indices = []
        self.host_physical_block_numbers: list[int] = []
        self.host_block_offsets = []

    def append(
        self,
        token_idx: int,
        physical_block_number: int,
        cache_level: CacheLevel,
        block_offset: int,
    ):
        if cache_level == CacheLevel.GPU_I_CACHE:
            self.gpu_num_tokens += 1
            self.gpu_token_indices.append(token_idx)
            self.gpu_physical_block_numbers.append(physical_block_number)
            self.gpu_block_offsets.append(block_offset)
        else:  # HOST_KV_CACHE & HOST_I_CACHE
            self.host_num_tokens += 1
            self.host_token_indices.append(token_idx)
            self.host_physical_block_numbers.append(physical_block_number)
            self.host_block_offsets.append(block_offset)

    def __repr__(self):
        return "CacheInsertMetadata(batch_idx={}, num_tokens={}, token_indices={}, physical_block_numbers={}, block_offsets={})".format(
            self.batch_idx,
            self.gpu_num_tokens,
            self.gpu_token_indices,
            self.gpu_physical_block_numbers,
            self.gpu_block_offsets,
        )


@dataclass
class IndCacheInsertMetaTuple:
    act: IndirectCacheInsertMetadata = None
    kv: IndirectCacheInsertMetadata = None


# NOTE: MetadataBasis is a class that transforms from_basis into metadata.
@dataclass
class RequestMetadataBasis:
    # metadata collecting the most basic vllm parameters from a request
    num_reqs: int = 0
    indirect_batch_size: int = 0
    is_prefill: bool = True
    input_tokens: list[int] = field(default_factory=list)
    input_positions: list[int] = field(default_factory=list)

    mask_indirect_batches: list[bool] = field(default_factory=list)
    mask_act_batches: list[bool] = field(default_factory=list)

    request_ids: list[int] = field(default_factory=list)
    sids: list[int] = field(default_factory=list)

    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ----------------------|
    #                                   |-- query_len ---|
    # seq_lens: [37]
    # context_lens: [0]
    # seq_lens: [38]
    # context_lens: [37]
    seq_lens: list[int] = field(default_factory=list)
    context_lens: list[int] = field(default_factory=list)
    max_seq_len: int = 0


@dataclass
class StoreMetadataBasis:
    # metadata needed for inserting into KV cache
    # host_kv_slot_mapping will be used later in direct-access.
    gpu_kv_cache_slot_mapping: list[int] = field(default_factory=list)
    host_kv_cache_slot_mapping: list[int] = field(default_factory=list)
    kv_buf_store_slot_mapping: list[int] = field(
        default_factory=list
    )  # store_slot_mapping is the list to store KV of tokens created in this iteration.

    ind_cache_insert_metadata_list: list[IndCacheInsertMetaTuple] = field(
        default_factory=list
    )


@dataclass
class LoadMetadataBasis:
    kv_block_tables: list[list[int]] = field(default_factory=list)
    buf_mapping: list[list[int]] = field(default_factory=list)

    # load_batch_size here means recompute batch size.
    num_using_kv_buf_blocks: int = 0  # number of kv buf blocks used in this iteration
    num_load_blocks: int = 0
    num_load_act_blocks: int = 0
    num_load_host_kv_blocks: int = 0
    num_load_blocks_list: list[int] = None
    num_load_host_kv_tokens: int = 0

    act_cache_positions: list[int] = field(default_factory=list)

    # (load_buf dst, indirect cache src)
    gpu_act_block_gathering_table: list[tuple[int, int]] = field(default_factory=list)
    host_act_block_gathering_table: list[tuple[int, int]] = field(default_factory=list)

    host_kv_block_gathering_table: list[tuple[int, int]] = field(default_factory=list)

    # mapping holding the position to put into kv_buf after recompute
    kv_buf_load_act_slot_mapping: list[int] = field(default_factory=list)
    kv_buf_load_kv_slot_mapping: list[int] = field(default_factory=list)


@dataclass
class CaptureMetadataBasis:
    req_basis: RequestMetadataBasis = None
    store_basis: StoreMetadataBasis = None
    load_basis: LoadMetadataBasis = None


class CapturePrefillMetadataBasisFactory:
    def __init__(
        self,
        block_size: int,
        parallel_config: ParallelConfig,
        after_profile: bool = True,
    ):
        """
        input_tokens:
            - [sum of prompt_len]
            - input token_ids of the prompt

        input_positions:
            - [sum of prompt_len]
            - input positions of the prompt

        slot_mapping:
            - [sum of prompt_len]
            - KV cache slot idx where the prompt's KV gen results will be stored
            - slot_idx = physical_block_number * block_size + block_offset


        (not implemented) u_slot_mapping:
            - [sum of max_prompt_len]
            - Unified cache slot idx where the prompt's KV gen results will be stored
            - slot_idx = physical_block_number * block_size = block_offset

        icache_insert_metadata_list:
            - [load_batch_size]
            - metadata for storing the prompt's input vector in icache
            - only stores metadata for tokens that need to be stored in icache.
        """
        self.parallel_config = parallel_config
        self.block_size = block_size
        self.after_profile = after_profile

        self.input_tokens: list[int] = []
        self.input_positions: list[int] = []
        self.gpu_kv_slot_mapping: list[int] = []
        self.host_kv_slot_mapping: list[int] = []
        self.ind_cache_insert_meta_list: list[IndCacheInsertMetaTuple] = []

        self.seq_lens = []  # prompt_len list to determine max_prompt_len
        self.context_lens = []  # context_lens=0 in prefill if not using chunked prefill
        self.cum_seq_lens = 0

    def fetch_from_inputs(self, seq_group_metadata: SequenceGroupMetadata) -> int:
        assert seq_group_metadata.is_prompt

        # NOTE: in capture, seq_data is directly put into sg_metadata.
        seq_data = seq_group_metadata.seq_data
        prompt_tokens = seq_data.get_token_ids()
        prompt_len = len(prompt_tokens)
        self.seq_lens.append(prompt_len)
        self.context_lens.append(0)

        self.input_tokens.extend(prompt_tokens)
        self.input_positions.extend(list(range(prompt_len)))

        # if seq_group_metadata.kv_block_tables is None:
        if not self.after_profile:
            # During memory profiling, the block tables are not initialized
            # yet. In this case, we just use a dummy slot mapping.
            self.gpu_kv_slot_mapping.extend([_PAD_SLOT_ID] * prompt_len)
            self.host_kv_slot_mapping.extend([_PAD_SLOT_ID] * prompt_len)
            # In profile phase, slot_mapping is created in fetch_from_inputs,
            # not in generate_mapping.
            return prompt_len

        return prompt_len

    def generate_mapping(
        self,
        indirect_batch_idx: int,
        prompt_len: int,
        seq_group_metadata: SequenceGroupMetadata,
    ) -> tuple[bool, bool]:
        # gpu_kv_slot_mapping = []
        # host_kv_slot_mapping = []
        block_table: CaptureBlockTable = seq_group_metadata.block_tables
        start_token_idx = self.cum_seq_lens
        ind_act_cache_insert_metadata = IndirectCacheInsertMetadata(
            indirect_batch_idx,
            seq_group_metadata.request_id,
            seq_group_metadata.sid,
            start_token_idx=start_token_idx,
        )
        ind_kv_cache_insert_metadata = IndirectCacheInsertMetadata(
            indirect_batch_idx,
            seq_group_metadata.request_id,
            seq_group_metadata.sid,
            start_token_idx=start_token_idx,
        )
        # NOTE: icache contains not only act but also host kv.
        is_there_indirect_block: bool = False
        is_there_act_block: bool = False

        for i in range(prompt_len):
            logical_block_number = i // self.block_size
            block: CaptureBlock = block_table.blocks[logical_block_number]
            cache_level = block.cache_level
            physical_block_number = block.block_id

            block_offset = i % self.block_size
            if block.is_da_block:  # direct-accessable block w/o buffer
                # For Direct Accessable Block
                slot = physical_block_number * self.block_size + block_offset
                if block.is_gpu_block:
                    self.gpu_kv_slot_mapping.append(slot)
                    self.host_kv_slot_mapping.append(-1)
                else:
                    self.gpu_kv_slot_mapping.append(-1)
                    self.host_kv_slot_mapping.append(slot)

            else:
                # For Indirect Accessable Block
                self.gpu_kv_slot_mapping.append(-1)
                self.host_kv_slot_mapping.append(-1)
                is_there_indirect_block = True

                if block.is_act_block:
                    is_there_act_block = True
                    ind_act_cache_insert_metadata.append(
                        i, physical_block_number, cache_level, block_offset
                    )
                elif block.is_host_kv_block:
                    ind_kv_cache_insert_metadata.append(
                        i, physical_block_number, cache_level, block_offset
                    )

        # self.gpu_kv_slot_mapping.append(gpu_kv_slot_mapping)
        # self.host_kv_slot_mapping.append(host_kv_slot_mapping)
        if is_there_indirect_block:
            self.ind_cache_insert_meta_list.append(
                IndCacheInsertMetaTuple(
                    ind_act_cache_insert_metadata, ind_kv_cache_insert_metadata
                )
            )

        return is_there_indirect_block, is_there_act_block

    def create(
        self, seq_group_metadata_list: list[SequenceGroupMetadata]
    ) -> CaptureMetadataBasis:
        indirect_batch_idx = 0
        request_ids: list[int] = []
        sids: list[int] = []
        mask_indirect_batches: list[bool] = []
        mask_act_batches: list[bool] = []
        for seq_group_metadata in seq_group_metadata_list:
            prompt_len = self.fetch_from_inputs(seq_group_metadata)
            request_ids.append(seq_group_metadata.request_id)
            sids.append(seq_group_metadata.sid)
            if not self.after_profile:
                # During memory profiling, the block tables are not initialized yet.
                continue

            is_there_indirect_block, is_there_act_block = self.generate_mapping(
                indirect_batch_idx, prompt_len, seq_group_metadata
            )
            self.cum_seq_lens += prompt_len

            if is_there_indirect_block:
                indirect_batch_idx += 1
                mask_indirect_batches.append(True)
                mask_act_batches.append(is_there_act_block)
            else:
                mask_indirect_batches.append(False)
                mask_act_batches.append(False)

        max_prompt_len = max(self.seq_lens)

        request_meta_basis = RequestMetadataBasis(
            num_reqs=len(self.seq_lens),
            is_prefill=True,
            input_tokens=self.input_tokens,
            input_positions=self.input_positions,
            mask_indirect_batches=mask_indirect_batches,
            request_ids=request_ids,
            sids=sids,
            seq_lens=self.seq_lens,
            context_lens=self.context_lens,
            max_seq_len=max_prompt_len,
        )

        store_meta_basis = StoreMetadataBasis(
            gpu_kv_cache_slot_mapping=self.gpu_kv_slot_mapping,
            host_kv_cache_slot_mapping=self.host_kv_slot_mapping,
            kv_buf_store_slot_mapping=None,
            ind_cache_insert_metadata_list=self.ind_cache_insert_meta_list,
        )

        load_meta_basis = LoadMetadataBasis(
            kv_block_tables=None,
            buf_mapping=None,
            num_using_kv_buf_blocks=0,
            num_load_blocks=0,
            num_load_act_blocks=0,
            num_load_host_kv_blocks=0,
            num_load_blocks_list=None,
            act_cache_positions=None,
            gpu_act_block_gathering_table=None,
            host_act_block_gathering_table=None,
            host_kv_block_gathering_table=None,
            kv_buf_load_act_slot_mapping=None,
            kv_buf_load_kv_slot_mapping=None,
        )

        basis = CaptureMetadataBasis(
            req_basis=request_meta_basis,
            store_basis=store_meta_basis,
            load_basis=load_meta_basis,
        )

        return basis


class CaptureDecodeMetadataBasisFactory:
    def __init__(
        self,
        block_size: int,
        parallel_config: ParallelConfig,
        after_profile: bool = True,
        flag_compression: bool = False,
    ):
        self.block_size = block_size
        self.parallel_config = parallel_config
        self.after_profile = after_profile
        self.flag_compression = flag_compression

    def create(self, seq_group_metadata_list: list[SequenceGroupMetadata]):
        req_basis = self.create_request_metadata_basis(seq_group_metadata_list)
        load_basis, store_basis = self.create_load_store_compact_metadata_basis(
            seq_group_metadata_list, req_basis
        )
        basis = CaptureMetadataBasis(
            req_basis=req_basis,
            store_basis=store_basis,
            load_basis=load_basis,
        )
        return basis

    def create_request_metadata_basis(
        self, seq_group_metadata_list: list[SequenceGroupMetadata]
    ):
        num_reqs = len(seq_group_metadata_list)
        input_tokens: list[int] = []
        input_positions: list[int] = []
        mask_indirect_batches: list[bool] = []
        mask_act_batches: list[bool] = []
        sids: list[int] = []
        request_ids: list[int] = []
        seq_lens: list[int] = []
        context_lens: list[int] = []
        max_seq_len = 0

        for batch_idx, seq_group_metadata in enumerate(seq_group_metadata_list):
            assert not seq_group_metadata.is_prompt
            sid = seq_group_metadata.sid
            seq_id = seq_group_metadata.seq_ids[0]
            sids.append(seq_group_metadata.sid)
            request_ids.append(seq_group_metadata.request_id)

            seq_data = seq_group_metadata.seq_data
            generation_token = seq_data.get_last_token_id()
            input_tokens.append(generation_token)

            seq_len = seq_data.get_len()
            seq_lens.append(seq_len)

            # NOTE: position is the position of this iter's input
            # The position of the token to be created this time is seq_len.
            position = seq_len - 1
            input_positions.append(position)

            context_len = seq_len - 1
            context_lens.append(context_len)

            if seq_group_metadata.block_tables.has_indirect_block:
                mask_indirect_batches.append(True)
                mask_act_batches.append(seq_group_metadata.block_tables.has_act_block)
            else:
                mask_indirect_batches.append(False)
                mask_act_batches.append(False)

        max_seq_len = max(seq_lens)

        return RequestMetadataBasis(
            num_reqs=num_reqs,
            indirect_batch_size=num_reqs,
            is_prefill=False,
            input_tokens=input_tokens,
            input_positions=input_positions,
            mask_indirect_batches=mask_indirect_batches,
            mask_act_batches=mask_act_batches,
            request_ids=request_ids,
            sids=sids,
            seq_lens=seq_lens,
            context_lens=context_lens,
            max_seq_len=max_seq_len,
        )

    def create_load_store_metadata_basis(
        self,
        seq_group_metadata_list: list[SequenceGroupMetadata],
        req_basis: RequestMetadataBasis,
    ):
        kv_block_tables: list[list[int]] = []
        buf_mappings: list[list[int]] = []
        kv_buf_load_act_slot_mapping: list[int] = []
        kv_buf_load_kv_slot_mapping: list[int] = []

        # Satisfies num_load_blocks <= num_using_kv_buf_blocks.
        num_using_kv_buf_blocks: int = 0  # number of kv buf blocks actually used in attn
        num_load_blocks: int = 0  # number of blocks loaded from indirect cache
        num_load_act_blocks: int = 0
        num_load_host_kv_blocks: int = 0
        num_load_blocks_list: list[int] = []
        num_load_host_kv_tokens: int = 0  # used in recompute benchmark
        act_cache_positions: list[int] = []
        gpu_act_block_gathering_table: list[tuple[int, int]] = []
        host_act_block_gathering_table: list[tuple[int, int]] = []
        host_kv_block_gathering_table: list[tuple[int, int]] = []

        gpu_kv_cache_slot_mapping: list[int] = []
        host_kv_cache_slot_mapping: list[int] = []
        kv_buf_store_slot_mapping: list[int] = []
        ind_cache_insert_metadata_list: list[IndCacheInsertMetaTuple] = []

        for batch_idx, seq_group_metadata in enumerate(seq_group_metadata_list):
            ind_act_cache_insert_metadata = None
            ind_kv_cache_insert_metadata = None
            seq_data = seq_group_metadata.seq_data
            request_id = seq_group_metadata.request_id
            sid = seq_group_metadata.sid
            position = req_basis.input_positions[batch_idx]

            has_indirect_block = False
            has_act_block = False

            if req_basis.mask_indirect_batches[batch_idx]:
                ind_act_cache_insert_metadata = IndirectCacheInsertMetadata(
                    batch_idx=batch_idx,
                    request_id=request_id,
                    sid=sid,
                    start_token_idx=batch_idx,
                )
                ind_kv_cache_insert_metadata = IndirectCacheInsertMetadata(
                    batch_idx=batch_idx,
                    request_id=request_id,
                    sid=sid,
                    start_token_idx=batch_idx,
                )
                num_load_blocks_list.append(0)

                has_indirect_block = True
                if req_basis.mask_act_batches[batch_idx]:
                    has_act_block = True

            if has_act_block:
                act_cache_positions.extend(
                    seq_group_metadata.block_tables.act_cache_positions
                )
                len_icache_positions = len(act_cache_positions)
                if (
                    len_icache_positions > 0
                    and len_icache_positions % self.block_size != 0
                ):
                    for _ in range(
                        self.block_size - len_icache_positions % self.block_size
                    ):
                        # seems like padding is needed for positions in llama?
                        act_cache_positions.append(0)

            # NOTE: kv_block_table and buf_mapping have values in block units.
            kv_block_table: list[int] = []
            buf_mapping: list[int] = []
            for block_idx, block in enumerate(seq_group_metadata.block_tables.blocks):
                physical_block_number = block.block_id

                if block.is_da_block:
                    kv_block_table.append(physical_block_number)
                    if block.cache_level == CacheLevel.GPU_KV_CACHE:
                        buf_mapping.append(0)
                    else:
                        buf_mapping.append(2)
                    continue

                # From here is indirect block routine
                # The reason for loading only when there's more than one token_id is,
                # when there's only one token_id, it hasn't entered the KV cache yet
                # because it's the stage of forwarding the token.
                # KV or act created in this forward enters the indirect cache.
                if len(block.token_ids) <= 1:
                    kv_block_table.append(num_using_kv_buf_blocks)
                    buf_mapping.append(1)

                    num_using_kv_buf_blocks += 1
                    continue

                is_act_block = False
                if block.is_gpu_block:
                    # (load_buf dst, indirect cache src)

                    gpu_act_block_gathering_table.append(
                        (num_load_act_blocks, physical_block_number)
                    )
                    num_load_act_blocks += 1
                    is_act_block = True
                else:
                    if block.is_host_kv_block:
                        host_kv_block_gathering_table.append(
                            (num_load_host_kv_blocks, physical_block_number)
                        )
                        num_load_host_kv_blocks += 1
                        is_act_block = False
                    else:
                        host_act_block_gathering_table.append(
                            (num_load_act_blocks, physical_block_number)
                        )
                        num_load_act_blocks += 1
                        is_act_block = True

                num_kv_buf_load_slot_mappings = 0
                if block.num_empty_slots == 0:
                    # TODO: it would be good to utilize vllm's computed_tokens.
                    # If it's the last token, the last slot is not put into recompute_buf.
                    # If it's not the last token, put all block_size items.
                    num_blocks = len(seq_group_metadata.block_tables.blocks)
                    # can it be cond last block??
                    cond_last_block = block_idx == num_blocks - 1
                    cond_last_slot = (
                        block_idx == num_blocks - 2
                    ) and seq_group_metadata.block_tables.blocks[
                        num_blocks - 1
                    ].is_empty
                    if cond_last_block or cond_last_slot:
                        # when the last block is an icache block
                        num_kv_buf_load_slot_mappings = self.block_size - 1
                    else:
                        num_kv_buf_load_slot_mappings = self.block_size
                else:
                    num_kv_buf_load_slot_mappings = (
                        self.block_size - block.num_empty_slots - 1
                    )

                for j in range(num_kv_buf_load_slot_mappings):
                    if is_act_block:
                        kv_buf_load_act_slot_mapping.append(
                            num_using_kv_buf_blocks * self.block_size + j
                        )
                    else:
                        kv_buf_load_kv_slot_mapping.append(
                            num_using_kv_buf_blocks * self.block_size + j
                        )

                # NOTE: to get the number of tokens to full-recompute
                # add num_kv_buf_load_slot_mappings when it's not a GPU block.
                if block.is_host_kv_block:
                    num_load_host_kv_tokens += num_kv_buf_load_slot_mappings

                num_load_blocks += 1
                num_load_blocks_list[-1] += 1

                kv_block_table.append(num_using_kv_buf_blocks)
                buf_mapping.append(1)
                num_using_kv_buf_blocks += 1

            # pad kv_buf_load_slot_mapping with block_size for each batch.
            # load_act_slot_mapping
            len_kv_buf_load_act_slot_mapping = len(kv_buf_load_act_slot_mapping)
            if (
                len_kv_buf_load_act_slot_mapping > 0
                and len_kv_buf_load_act_slot_mapping % self.block_size != 0
            ):
                for _ in range(
                    self.block_size
                    - (len_kv_buf_load_act_slot_mapping % self.block_size)
                ):
                    kv_buf_load_act_slot_mapping.append(_PAD_SLOT_ID)

            # load_kv_slot_mapping
            len_kv_buf_load_kv_slot_mapping = len(kv_buf_load_kv_slot_mapping)
            if (
                len_kv_buf_load_kv_slot_mapping > 0
                and len_kv_buf_load_kv_slot_mapping % self.block_size != 0
            ):
                for _ in range(
                    self.block_size
                    - (len_kv_buf_load_kv_slot_mapping % self.block_size)
                ):
                    kv_buf_load_kv_slot_mapping.append(_PAD_SLOT_ID)

            kv_block_tables.append(kv_block_table)
            buf_mappings.append(buf_mapping)

            # NOTE: from here is StoreMetadataBasis creation
            block = seq_group_metadata.block_tables.blocks[position // self.block_size]
            physical_block_number = block.block_id
            block_offset = position % self.block_size

            if block.is_da_block:
                slot = physical_block_number * self.block_size + block_offset
                if block.is_gpu_block:
                    gpu_kv_cache_slot_mapping.append(slot)
                    host_kv_cache_slot_mapping.append(-1)
                    kv_buf_store_slot_mapping.append(-1)
                else:
                    gpu_kv_cache_slot_mapping.append(-1)
                    host_kv_cache_slot_mapping.append(slot)
                    kv_buf_store_slot_mapping.append(-1)

            else:
                if block.is_act_block:
                    ind_act_cache_insert_metadata.append(
                        0, physical_block_number, block.cache_level, block_offset
                    )
                else:
                    ind_kv_cache_insert_metadata.append(
                        0, physical_block_number, block.cache_level, block_offset
                    )

                kv_buf_block_number = num_using_kv_buf_blocks - 1

                slot = kv_buf_block_number * self.block_size + block_offset
                gpu_kv_cache_slot_mapping.append(-1)
                host_kv_cache_slot_mapping.append(-1)
                kv_buf_store_slot_mapping.append(slot)

            if has_indirect_block:
                ind_cache_insert_metadata_list.append(
                    IndCacheInsertMetaTuple(
                        ind_act_cache_insert_metadata, ind_kv_cache_insert_metadata
                    )
                )

        load_basis = LoadMetadataBasis(
            kv_block_tables=kv_block_tables,
            buf_mapping=buf_mappings,
            num_using_kv_buf_blocks=num_using_kv_buf_blocks,
            num_load_blocks=num_load_blocks,
            num_load_act_blocks=num_load_act_blocks,
            num_load_host_kv_blocks=num_load_host_kv_blocks,
            num_load_blocks_list=num_load_blocks_list,
            num_load_host_kv_tokens=num_load_host_kv_tokens,
            act_cache_positions=act_cache_positions,
            gpu_act_block_gathering_table=gpu_act_block_gathering_table,
            host_act_block_gathering_table=host_act_block_gathering_table,
            host_kv_block_gathering_table=host_kv_block_gathering_table,
            kv_buf_load_act_slot_mapping=kv_buf_load_act_slot_mapping,
            kv_buf_load_kv_slot_mapping=kv_buf_load_kv_slot_mapping,
        )
        store_basis = StoreMetadataBasis(
            gpu_kv_cache_slot_mapping=gpu_kv_cache_slot_mapping,
            host_kv_cache_slot_mapping=host_kv_cache_slot_mapping,
            kv_buf_store_slot_mapping=kv_buf_store_slot_mapping,
            ind_cache_insert_metadata_list=ind_cache_insert_metadata_list,
        )

        return load_basis, store_basis

    def create_load_store_compact_metadata_basis(
        self,
        seq_group_metadata_list: list[SequenceGroupMetadata],
        req_basis: RequestMetadataBasis,
    ):
        kv_block_tables: list[list[int]] = []
        buf_mappings: list[list[int]] = []
        kv_buf_load_act_slot_mapping: list[int] = []
        kv_buf_load_kv_slot_mapping: list[int] = []

        # Satisfies num_load_blocks <= num_using_kv_buf_blocks.
        num_using_kv_buf_blocks: int = 0  # number of kv buf blocks actually used in attn
        num_load_blocks: int = 0  # number of blocks loaded from indirect cache
        num_load_act_blocks: int = 0
        num_load_host_kv_blocks: int = 0
        num_load_blocks_list: list[int] = []
        num_load_host_kv_tokens: int = 0  # used in recompute benchmark
        act_cache_positions: list[int] = []
        gpu_act_block_gathering_table: list[tuple[int, int]] = []
        host_act_block_gathering_table: list[tuple[int, int]] = []
        host_kv_block_gathering_table: list[tuple[int, int]] = []

        gpu_kv_cache_slot_mapping: list[int] = []
        host_kv_cache_slot_mapping: list[int] = []
        kv_buf_store_slot_mapping: list[int] = []
        ind_cache_insert_metadata_list: list[IndCacheInsertMetaTuple] = []

        @dataclass
        class LoadBlock:
            block_type: Literal["gpu_act", "host_act", "host_kv"] = None
            batch_idx: int = None
            physical_block_number: int = None
            kv_buf_load_slot_mapping: list[int] = field(default_factory=list)

        gpu_act_blocks: list[LoadBlock] = []
        host_act_blocks: list[LoadBlock] = []
        host_kv_blocks: list[LoadBlock] = []

        for batch_idx, seq_group_metadata in enumerate(seq_group_metadata_list):
            ind_act_cache_insert_metadata = None
            ind_kv_cache_insert_metadata = None
            seq_data = seq_group_metadata.seq_data
            request_id = seq_group_metadata.request_id
            sid = seq_group_metadata.sid
            position = req_basis.input_positions[batch_idx]

            has_indirect_block = False
            has_act_block = False

            if req_basis.mask_indirect_batches[batch_idx]:
                ind_act_cache_insert_metadata = IndirectCacheInsertMetadata(
                    batch_idx=batch_idx,
                    request_id=request_id,
                    sid=sid,
                    start_token_idx=batch_idx,
                )
                ind_kv_cache_insert_metadata = IndirectCacheInsertMetadata(
                    batch_idx=batch_idx,
                    request_id=request_id,
                    sid=sid,
                    start_token_idx=batch_idx,
                )
                num_load_blocks_list.append(0)

                has_indirect_block = True
                if req_basis.mask_act_batches[batch_idx]:
                    has_act_block = True

            act_cache_positions = []
            # if has_act_block:
            #     act_cache_positions.extend(
            #         seq_group_metadata.block_tables.act_cache_positions
            #     )
            #     len_icache_positions = len(act_cache_positions)
            #     if len_icache_positions > 0 and len_icache_positions % self.block_size != 0:
            #         for _ in range(
            #             self.block_size - len_icache_positions % self.block_size
            #         ):
            #             # seems like padding is needed for positions in llama?
            #             act_cache_positions.append(0)

            # NOTE: kv_block_table and buf_mapping have values in block units.
            kv_block_table: list[int] = []
            buf_mapping: list[int] = []
            for block_idx, block in enumerate(seq_group_metadata.block_tables.blocks):
                physical_block_number = block.block_id

                if block.is_da_block:
                    kv_block_table.append(physical_block_number)
                    if block.cache_level == CacheLevel.GPU_KV_CACHE:
                        buf_mapping.append(0)
                    else:
                        buf_mapping.append(2)
                    continue

                # From here is indirect block routine
                # The reason for loading only when there's more than one token_id is,
                # when there's only one token_id, it hasn't entered the KV cache yet
                # because it's the stage of forwarding the token.
                # KV or act created in this forward enters the indirect cache.
                if len(block.token_ids) <= 1:
                    kv_block_table.append(num_using_kv_buf_blocks)
                    buf_mapping.append(1)

                    num_using_kv_buf_blocks += 1
                    continue

                block_type: Literal["gpu_act", "host_act", "host_kv"] = None
                is_act_block = False
                if block.is_gpu_block:
                    # (load_buf dst, indirect cache src)

                    # gpu_act_block_gathering_table.append(
                    #     (num_load_act_blocks, physical_block_number)
                    # )
                    num_load_act_blocks += 1
                    is_act_block = True
                    block_type = "gpu_act"
                else:
                    if block.is_host_kv_block:
                        # host_kv_block_gathering_table.append(
                        #     (num_load_host_kv_blocks, physical_block_number)
                        # )
                        num_load_host_kv_blocks += 1
                        is_act_block = False
                        block_type = "host_kv"
                    else:
                        # host_act_block_gathering_table.append(
                        #     (num_load_act_blocks, physical_block_number)
                        # )
                        num_load_act_blocks += 1
                        is_act_block = True
                        block_type = "host_act"

                load_block = LoadBlock(
                    block_type=block_type,
                    batch_idx=batch_idx,
                    physical_block_number=physical_block_number,
                    kv_buf_load_slot_mapping=[],
                )

                num_kv_buf_load_slot_mappings = 0
                if block.num_empty_slots == 0:
                    # TODO: it would be good to utilize vllm's computed_tokens.
                    # If it's the last token, the last slot is not put into recompute_buf.
                    # If it's not the last token, put all block_size items.
                    num_blocks = len(seq_group_metadata.block_tables.blocks)
                    # can it be cond last block??
                    cond_last_block = block_idx == num_blocks - 1
                    cond_last_slot = (
                        block_idx == num_blocks - 2
                    ) and seq_group_metadata.block_tables.blocks[
                        num_blocks - 1
                    ].is_empty
                    if cond_last_block or cond_last_slot:
                        # when the last block is an icache block
                        num_kv_buf_load_slot_mappings = self.block_size - 1
                    else:
                        num_kv_buf_load_slot_mappings = self.block_size
                else:
                    num_kv_buf_load_slot_mappings = (
                        self.block_size - block.num_empty_slots - 1
                    )

                kv_buf_load_slot_mapping: list[int] = []
                for j in range(self.block_size):
                    if j < num_kv_buf_load_slot_mappings:
                        kv_buf_load_slot_mapping.append(
                            num_using_kv_buf_blocks * self.block_size + j
                        )
                    else:
                        kv_buf_load_slot_mapping.append(_PAD_SLOT_ID)

                load_block.kv_buf_load_slot_mapping = kv_buf_load_slot_mapping
                if load_block.block_type == "gpu_act":
                    gpu_act_blocks.append(load_block)
                elif load_block.block_type == "host_act":
                    host_act_blocks.append(load_block)
                else:
                    host_kv_blocks.append(load_block)

                # NOTE: to get the number of tokens to full-recompute
                # add num_kv_buf_load_slot_mappings when it's not a GPU block.
                if block.is_host_kv_block:
                    num_load_host_kv_tokens += num_kv_buf_load_slot_mappings

                num_load_blocks += 1
                num_load_blocks_list[-1] += 1

                kv_block_table.append(num_using_kv_buf_blocks)
                buf_mapping.append(1)
                num_using_kv_buf_blocks += 1

            # # pad kv_buf_load_slot_mapping with block_size for each batch.
            # # load_act_slot_mapping
            # len_kv_buf_load_act_slot_mapping = len(kv_buf_load_act_slot_mapping)
            # if (
            #     len_kv_buf_load_act_slot_mapping > 0
            #     and len_kv_buf_load_act_slot_mapping % self.block_size != 0
            # ):
            #     for _ in range(
            #         self.block_size - (len_kv_buf_load_act_slot_mapping % self.block_size)
            #     ):
            #         kv_buf_load_act_slot_mapping.append(_PAD_SLOT_ID)

            # # load_kv_slot_mapping
            # len_kv_buf_load_kv_slot_mapping = len(kv_buf_load_kv_slot_mapping)
            # if (
            #     len_kv_buf_load_kv_slot_mapping > 0
            #     and len_kv_buf_load_kv_slot_mapping % self.block_size != 0
            # ):
            #     for _ in range(
            #         self.block_size - (len_kv_buf_load_kv_slot_mapping % self.block_size)
            #     ):
            #         kv_buf_load_kv_slot_mapping.append(_PAD_SLOT_ID)

            kv_block_tables.append(kv_block_table)
            buf_mappings.append(buf_mapping)

            # NOTE: from here is StoreMetadataBasis creation
            block = seq_group_metadata.block_tables.blocks[position // self.block_size]
            physical_block_number = block.block_id
            block_offset = position % self.block_size

            if block.is_da_block:
                slot = physical_block_number * self.block_size + block_offset
                if block.is_gpu_block:
                    gpu_kv_cache_slot_mapping.append(slot)
                    host_kv_cache_slot_mapping.append(-1)
                    kv_buf_store_slot_mapping.append(-1)
                else:
                    gpu_kv_cache_slot_mapping.append(-1)
                    host_kv_cache_slot_mapping.append(slot)
                    kv_buf_store_slot_mapping.append(-1)

            else:
                if block.is_act_block:
                    ind_act_cache_insert_metadata.append(
                        0, physical_block_number, block.cache_level, block_offset
                    )
                else:
                    ind_kv_cache_insert_metadata.append(
                        0, physical_block_number, block.cache_level, block_offset
                    )

                kv_buf_block_number = num_using_kv_buf_blocks - 1

                slot = kv_buf_block_number * self.block_size + block_offset
                gpu_kv_cache_slot_mapping.append(-1)
                host_kv_cache_slot_mapping.append(-1)
                kv_buf_store_slot_mapping.append(slot)

            if has_indirect_block:
                ind_cache_insert_metadata_list.append(
                    IndCacheInsertMetaTuple(
                        ind_act_cache_insert_metadata, ind_kv_cache_insert_metadata
                    )
                )

        # now sort blocks here
        gpu_act_blocks.sort(key=lambda x: x.physical_block_number)
        host_act_blocks.sort(key=lambda x: x.physical_block_number)
        host_kv_blocks.sort(key=lambda x: x.physical_block_number)

        load_act_block_idx = 0
        load_kv_block_idx = 0
        for block in gpu_act_blocks:
            kv_buf_load_act_slot_mapping.extend(block.kv_buf_load_slot_mapping)
            gpu_act_block_gathering_table.append(
                (load_act_block_idx, block.physical_block_number)
            )
            load_act_block_idx += 1

        for block in host_act_blocks:
            kv_buf_load_act_slot_mapping.extend(block.kv_buf_load_slot_mapping)
            host_act_block_gathering_table.append(
                (load_act_block_idx, block.physical_block_number)
            )
            load_act_block_idx += 1

        for block in host_kv_blocks:
            kv_buf_load_kv_slot_mapping.extend(block.kv_buf_load_slot_mapping)
            host_kv_block_gathering_table.append(
                (load_kv_block_idx, block.physical_block_number)
            )
            load_kv_block_idx += 1

        load_basis = LoadMetadataBasis(
            kv_block_tables=kv_block_tables,
            buf_mapping=buf_mappings,
            num_using_kv_buf_blocks=num_using_kv_buf_blocks,
            num_load_blocks=num_load_blocks,
            num_load_act_blocks=num_load_act_blocks,
            num_load_host_kv_blocks=num_load_host_kv_blocks,
            num_load_blocks_list=num_load_blocks_list,
            num_load_host_kv_tokens=num_load_host_kv_tokens,
            act_cache_positions=act_cache_positions,
            gpu_act_block_gathering_table=gpu_act_block_gathering_table,
            host_act_block_gathering_table=host_act_block_gathering_table,
            host_kv_block_gathering_table=host_kv_block_gathering_table,
            kv_buf_load_act_slot_mapping=kv_buf_load_act_slot_mapping,
            kv_buf_load_kv_slot_mapping=kv_buf_load_kv_slot_mapping,
        )
        store_basis = StoreMetadataBasis(
            gpu_kv_cache_slot_mapping=gpu_kv_cache_slot_mapping,
            host_kv_cache_slot_mapping=host_kv_cache_slot_mapping,
            kv_buf_store_slot_mapping=kv_buf_store_slot_mapping,
            ind_cache_insert_metadata_list=ind_cache_insert_metadata_list,
        )

        return load_basis, store_basis


@dataclass
class RequestMetadata:
    # metadata collecting the most basic vllm parameters from a request
    num_reqs: int = 0
    indirect_batch_size: int = 0
    is_prefill: bool = None
    input_tokens: torch.Tensor = None
    input_positions: torch.Tensor = None

    mask_indirect_batches: list[bool] = None
    mask_act_batches: list[bool] = None

    request_ids: list[int] = None
    sids: list[int] = None

    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ----------------------|
    #                                   |-- query_len ---|
    # seq_lens: [37]
    # context_lens: [0]
    # seq_lens: [38]
    # context_lens: [37]
    seq_lens: torch.Tensor = None
    seq_lens_list: list[int] = field(default_factory=list)
    context_lens: list[int] = field(default_factory=list)
    max_seq_len: int = 0
    attn_bias: Optional[AttentionBias] = None

    @staticmethod
    def from_basis(rmb: RequestMetadataBasis, device: str) -> "RequestMetadata":
        num_reqs = rmb.num_reqs
        indirect_batch_size = rmb.indirect_batch_size
        is_prefill = rmb.is_prefill

        # NOTE: there is no padding since vllm 0.4.2.
        input_tokens = torch.tensor(rmb.input_tokens, dtype=torch.long, device=device)
        input_positions = torch.tensor(
            rmb.input_positions, dtype=torch.long, device=device
        )

        mask_indirect_batches = rmb.mask_indirect_batches
        mask_act_batches = rmb.mask_act_batches
        request_ids = rmb.request_ids
        sids = rmb.sids

        seq_lens = torch.tensor(rmb.seq_lens, dtype=torch.int, device=device)
        seq_lens_list = rmb.seq_lens
        context_lens = torch.tensor(rmb.context_lens, dtype=torch.int, device=device)
        max_seq_len = rmb.max_seq_len

        return RequestMetadata(
            num_reqs=num_reqs,
            indirect_batch_size=indirect_batch_size,
            is_prefill=is_prefill,
            input_tokens=input_tokens,
            input_positions=input_positions,
            mask_indirect_batches=mask_indirect_batches,
            mask_act_batches=mask_act_batches,
            request_ids=request_ids,
            sids=sids,
            seq_lens=seq_lens,
            seq_lens_list=seq_lens_list,
            context_lens=context_lens,
            max_seq_len=max_seq_len,
        )


@dataclass
class StoreMetadata:
    # metadata needed for inserting into KV cache
    # host_kv_slot_mapping will be used later in direct-access.
    gpu_kv_cache_slot_mapping: list[int] = None
    host_kv_cache_slot_mapping: list[int] = None
    kv_buf_store_slot_mapping: list[int] = (
        None  # store_slot_mapping is the list to store KV of tokens created in this iteration.
    )

    ind_cache_insert_metadata_list: list[IndCacheInsertMetaTuple] = None

    @staticmethod
    def from_basis(
        is_prefill: bool, smb: StoreMetadataBasis, device: str
    ) -> "StoreMetadata":
        gpu_kv_cache_slot_mapping = torch.tensor(
            smb.gpu_kv_cache_slot_mapping, dtype=torch.long, device=device
        )
        host_kv_cache_slot_mapping = torch.tensor(
            smb.host_kv_cache_slot_mapping, dtype=torch.long, device=device
        )
        # host_act_cache_slot_mapping = torch.tensor(
        #     smb.host_act_cache_slot_mapping, dtype=torch.long, device=device
        # )
        ind_cache_insert_metadata_list = smb.ind_cache_insert_metadata_list

        if is_prefill:
            kv_buf_store_slot_mapping = None
        else:
            kv_buf_store_slot_mapping = torch.tensor(
                smb.kv_buf_store_slot_mapping, dtype=torch.long, device=device
            )

        return StoreMetadata(
            gpu_kv_cache_slot_mapping=gpu_kv_cache_slot_mapping,
            host_kv_cache_slot_mapping=host_kv_cache_slot_mapping,
            kv_buf_store_slot_mapping=kv_buf_store_slot_mapping,
            ind_cache_insert_metadata_list=ind_cache_insert_metadata_list,
        )


@dataclass
class LoadMetadata:
    kv_block_tables: list[list[int]] = field(default_factory=list)
    buf_mapping: list[list[int]] = field(default_factory=list)

    # load_batch_size here means recompute batch size.
    num_using_kv_buf_blocks: int = 0  # number of kv buf blocks used in this iteration
    num_load_blocks: int = 0
    num_load_act_blocks: int = 0
    num_load_host_kv_blocks: int = 0
    num_load_blocks_list: list[int] = None
    num_load_host_kv_tokens: int = 0  # used in full-recompute benchmark

    # seems like it was created to use in llama
    act_cache_positions: list[int] = field(default_factory=list)

    # (load_buf dst, indirect cache src)
    gpu_act_block_gathering_table: list[tuple[int, int]] = field(default_factory=list)
    host_act_block_gathering_table: list[tuple[int, int]] = field(default_factory=list)

    host_kv_block_gathering_table: list[tuple[int, int]] = field(default_factory=list)

    # mapping holding the position to put into kv_buf after recompute
    kv_buf_load_act_slot_mapping: torch.Tensor = field(default_factory=list)
    kv_buf_load_kv_slot_mapping: torch.Tensor = field(default_factory=list)

    @staticmethod
    def from_basis(
        is_prefill: bool, lmb: LoadMetadataBasis, device: str
    ) -> "LoadMetadata":
        if is_prefill:
            return LoadMetadata(
                kv_block_tables=None,
                buf_mapping=None,
                num_using_kv_buf_blocks=0,
                num_load_blocks=0,
                num_load_act_blocks=0,
                num_load_host_kv_blocks=0,
                num_load_blocks_list=None,
                num_load_host_kv_tokens=0,
                act_cache_positions=None,
                gpu_act_block_gathering_table=None,
                host_act_block_gathering_table=None,
                host_kv_block_gathering_table=None,
                kv_buf_load_act_slot_mapping=None,
                kv_buf_load_kv_slot_mapping=None,
            )

        max_block_len = 0
        for kv_block_table in lmb.kv_block_tables:
            max_block_len = max(max_block_len, len(kv_block_table))

        kv_block_tables = make_tensor_with_pad(
            lmb.kv_block_tables, max_block_len, pad=0, dtype=torch.int, device=device
        )
        buf_mapping = make_tensor_with_pad(
            lmb.buf_mapping,
            max_block_len,
            pad=_PAD_SLOT_ID,
            dtype=torch.int,
            device=device,
        )

        num_using_kv_buf_blocks = lmb.num_using_kv_buf_blocks
        num_load_blocks = lmb.num_load_blocks
        num_load_act_blocks = lmb.num_load_act_blocks
        num_load_host_kv_blocks = lmb.num_load_host_kv_blocks
        num_load_blocks_list = lmb.num_load_blocks_list
        num_load_host_tokens = lmb.num_load_host_kv_tokens

        # (outdated) positions passes a padded tensor when putting rotary_embedding
        # so pad with blocked_len.
        # WARNING: check how llama receives positions.
        act_cache_positions = make_tensor_with_pad(
            [lmb.act_cache_positions],
            len(lmb.act_cache_positions),
            pad=0,
            dtype=torch.long,
            device=device,
        )

        gpu_act_block_gathering_table = lmb.gpu_act_block_gathering_table
        host_act_block_gathering_table = lmb.host_act_block_gathering_table

        host_kv_block_gathering_table = lmb.host_kv_block_gathering_table

        kv_buf_load_act_slot_mapping = torch.tensor(
            lmb.kv_buf_load_act_slot_mapping, dtype=torch.long, device=device
        )
        kv_buf_load_kv_slot_mapping = torch.tensor(
            lmb.kv_buf_load_kv_slot_mapping, dtype=torch.long, device=device
        )

        return LoadMetadata(
            kv_block_tables=kv_block_tables,
            buf_mapping=buf_mapping,
            num_using_kv_buf_blocks=num_using_kv_buf_blocks,
            num_load_blocks=num_load_blocks,
            num_load_act_blocks=num_load_act_blocks,
            num_load_host_kv_blocks=num_load_host_kv_blocks,
            num_load_blocks_list=num_load_blocks_list,
            num_load_host_kv_tokens=num_load_host_tokens,
            act_cache_positions=act_cache_positions,
            gpu_act_block_gathering_table=gpu_act_block_gathering_table,
            host_act_block_gathering_table=host_act_block_gathering_table,
            host_kv_block_gathering_table=host_kv_block_gathering_table,
            kv_buf_load_act_slot_mapping=kv_buf_load_act_slot_mapping,
            kv_buf_load_kv_slot_mapping=kv_buf_load_kv_slot_mapping,
        )


@dataclass
class SparseMetadata:
    pass


@dataclass
class CaptureMetadata:
    req: RequestMetadata = None
    store: StoreMetadata = None
    load: LoadMetadata = None
    sparse: SparseMetadata = None

    @staticmethod
    def from_basis(
        cmb: CaptureMetadataBasis, device: str
    ) -> tuple[torch.Tensor, torch.Tensor, "CaptureMetadata"]:
        req = RequestMetadata.from_basis(cmb.req_basis, device)
        store = StoreMetadata.from_basis(
            cmb.req_basis.is_prefill, cmb.store_basis, device
        )
        load = LoadMetadata.from_basis(cmb.req_basis.is_prefill, cmb.load_basis, device)

        return (
            req.input_tokens,
            req.input_positions,
            CaptureMetadata(req=req, store=store, load=load, sparse=None),
        )

    def get_indirect_batch_size(self) -> int:
        return self.req.indirect_batch_size

    def has_indirect(self):
        return self.get_indirect_batch_size() > 0


# class CaptureMetadataBasis:

#     def __init__(
#         self,
#         num_reqs: int,
#         is_prompt: bool,
#         input_tokens: list[int],
#         input_positions: list[int],
#         gpu_kv_slot_mapping: list[int],
#         gpu_i_slot_mapping: list[int],
#         host_kv_slot_mapping: list[int],
#         icache_positions: list[int],
#         icache_insert_metadata_list: list[IndirectCacheInsertMetadata],
#         seq_lens: list[int],
#         context_lens: list[int],
#         max_seq_len: int,
#         kv_block_tables: list[int],
#         recompute_slot_mapping: list[int],
#         buf_mapping: list[int],
#         gpu_i_block_gathering_table: list[int],
#         host_i_block_gathering_table: list[int],
#         request_ids: list[int],
#         recompute_batch_size: int = 0,
#         num_recompute_blocks: int = 0,
#         num_load_recompute_blocks: int = 0,
#         num_load_recompute_blocks_list: list[int] = None,
#         sids: list[int] = None,
#         host_sp_block_gathering_tables: list[list[int]] = None,
#         host_sp_block_offsets: list[list[int]] = None,
#         host_sp_block_sids: list[int] = None,
#     ):
#         self.num_reqs = num_reqs
#         self.is_prompt = is_prompt
#         self.input_tokens = input_tokens
#         self.input_positions = input_positions

#         # NOTE: slot_mapping points to the physical block number in GPU where the generated KV will be stored.
#         # kv_slot_mapping points to kvcache, i_slot_mapping points to recompute_buf.
#         # slot_mapping proceeds with insertion in token units, so it has block_size * num_blocks entries.
#         self.gpu_kv_slot_mapping = gpu_kv_slot_mapping
#         self.gpu_i_slot_mapping = gpu_i_slot_mapping
#         self.host_kv_slot_mapping = host_kv_slot_mapping

#         self.icache_positions = icache_positions
#         self.icache_insert_metadata_list = icache_insert_metadata_list

#         # |---------- N-1 iteration --------|
#         # |---------------- N iteration ---------------------|
#         # |- tokenA -|......................|-- newTokens ---|
#         # |---------- context_len ----------|
#         # |-------------------- seq_len ----------------------|
#         #                                   |-- query_len ---|
#         # seq_lens: [37]
#         # context_lens: [0]
#         # seq_lens: [38]
#         # context_lens: [37]
#         self.seq_lens = seq_lens
#         self.context_lens = context_lens

#         self.max_seq_len = max_seq_len
#         # self.max_icache_context_len = max_icache_context_len

#         self.kv_block_tables = kv_block_tables
#         self.recompute_slot_mapping = recompute_slot_mapping
#         self.buf_mapping = buf_mapping
#         self.gpu_i_block_gathering_table = gpu_i_block_gathering_table
#         self.host_i_block_gathering_table = host_i_block_gathering_table
#         self.request_ids = request_ids
#         self.recompute_batch_size = recompute_batch_size
#         self.num_recompute_blocks = num_recompute_blocks
#         self.num_load_recompute_blocks = num_load_recompute_blocks
#         self.num_load_recompute_blocks_list = num_load_recompute_blocks_list
#         self.sids = sids
#         self.host_sp_block_gathering_tables = host_sp_block_gathering_tables
#         self.host_sp_block_offsets = host_sp_block_offsets
#         self.host_sp_block_sids = host_sp_block_sids  # sids to retrieve ro

#     def is_empty(self):
#         return self.num_reqs == 0


# class CapturePrefillMetadataBasisFactory:
#     def __init__(
#         self,
#         block_size: int,
#         parallel_config: ParallelConfig,
#         after_profile: bool = True,
#     ):
#         """
#         input_tokens:
#             - [batch_size, max_prompt_len]
#             - input token_ids of the prompt

#         input_positions:
#             - [batch_size, max_prompt_len]
#             - input positions of the prompt

#         slot_mapping:
#             - [batch_size, max_prompt_len]
#             - KV cache slot idx where the prompt's KV gen results will be stored
#             - slot_idx = physical_block_number * block_size + block_offset


#         (not implemented) u_slot_mapping:
#             - [batch_size, max_prompt_len]
#             - Unified cache slot idx where the prompt's KV gen results will be stored
#             - slot_idx = physical_block_number * block_size = block_offset

#         icache_insert_metadata_list:
#             - [recompute_batch_size, max_input_cache_prompt_len]
#             - metadata for storing the prompt's input vector in icache
#             - only stores metadata for tokens that need to be stored in icache.
#         """
#         self.parallel_config = parallel_config
#         self.block_size = block_size
#         self.after_profile = after_profile

#         self.input_tokens: list[int] = []
#         self.input_positions: list[int] = []
#         self.gpu_kv_slot_mapping: list[int] = []
#         self.host_kv_slot_mapping: list[int] = []
#         self.icache_insert_metadata_list: list[IndirectCacheInsertMetadata] = []

#         self.seq_lens = []  # prompt_len list to determine max_prompt_len
#         self.context_lens = []  # context_lens=0 in prefill if not using chunked prefill
#         self.cum_seq_lens = 0

#     def fetch_from_inputs(self, seq_group_metadata: SequenceGroupMetadata) -> int:
#         assert seq_group_metadata.is_prompt

#         # NOTE: in capture, seq_data is directly put into sg_metadata.
#         seq_data = seq_group_metadata.seq_data
#         prompt_tokens = seq_data.get_token_ids()
#         prompt_len = len(prompt_tokens)
#         self.seq_lens.append(prompt_len)
#         self.context_lens.append(0)

#         self.input_tokens.extend(prompt_tokens)
#         self.input_positions.extend(list(range(prompt_len)))

#         # if seq_group_metadata.kv_block_tables is None:
#         if not self.after_profile:
#             # During memory profiling, the block tables are not initialized
#             # yet. In this case, we just use a dummy slot mapping.
#             self.gpu_kv_slot_mapping.extend([_PAD_SLOT_ID] * prompt_len)
#             self.host_kv_slot_mapping.extend([_PAD_SLOT_ID] * prompt_len)
#             # In profile phase, slot_mapping is created in fetch_from_inputs,
#             # not in generate_mapping.
#             return prompt_len

#         return prompt_len

#     def generate_mapping(
#         self,
#         recompute_batch_idx: int,
#         prompt_len: int,
#         seq_group_metadata: SequenceGroupMetadata,
#     ):
#         # gpu_kv_slot_mapping = []
#         # host_kv_slot_mapping = []
#         block_table: CaptureBlockTable = seq_group_metadata.block_tables
#         start_token_idx = self.cum_seq_lens
#         icache_insert_metadata = IndirectCacheInsertMetadata(
#             recompute_batch_idx,
#             seq_group_metadata.request_id,
#             seq_group_metadata.sid,
#             start_token_idx=start_token_idx,
#         )
#         # NOTE: icache contains not only act but also host kv.
#         is_there_icache_block: bool = False

#         for i in range(prompt_len):
#             logical_block_number = i // self.block_size
#             block: CaptureBlock = block_table.blocks[logical_block_number]
#             cache_level = block.cache_level
#             physical_block_number = block.block_id

#             block_offset = i % self.block_size
#             if block.is_da_block:  # direct-accessable block w/o buffer
#                 # For KV block
#                 slot = physical_block_number * self.block_size + block_offset
#                 if block.is_gpu_block:
#                     self.gpu_kv_slot_mapping.append(slot)
#                     self.host_kv_slot_mapping.append(-1)
#                 else:
#                     self.gpu_kv_slot_mapping.append(-1)
#                     self.host_kv_slot_mapping.append(slot)

#             else:
#                 # For Act block
#                 icache_insert_metadata.append(
#                     i, physical_block_number, cache_level, block_offset
#                 )
#                 self.gpu_kv_slot_mapping.append(-1)
#                 self.host_kv_slot_mapping.append(-1)
#                 is_there_icache_block = True

#         # self.gpu_kv_slot_mapping.append(gpu_kv_slot_mapping)
#         # self.host_kv_slot_mapping.append(host_kv_slot_mapping)
#         if is_there_icache_block:
#             self.icache_insert_metadata_list.append(icache_insert_metadata)

#         return is_there_icache_block

#     def create(
#         self, seq_group_metadata_list: list[SequenceGroupMetadata]
#     ) -> CaptureMetadataBasis:
#         recompute_batch_idx = 0
#         request_ids: list[int] = []
#         sids: list[int] = []
#         for seq_group_metadata in seq_group_metadata_list:
#             prompt_len = self.fetch_from_inputs(seq_group_metadata)
#             request_ids.append(seq_group_metadata.request_id)
#             sids.append(seq_group_metadata.sid)
#             if not self.after_profile:
#                 # During memory profiling, the block tables are not initialized yet.
#                 continue

#             is_there_icache_insert = self.generate_mapping(
#                 recompute_batch_idx, prompt_len, seq_group_metadata
#             )
#             self.cum_seq_lens += prompt_len

#             if is_there_icache_insert:
#                 recompute_batch_idx += 1

#         max_prompt_len = max(self.seq_lens)
#         basis = CaptureMetadataBasis(
#             num_reqs=len(self.seq_lens),
#             is_prompt=True,
#             input_tokens=self.input_tokens,
#             input_positions=self.input_positions,
#             gpu_kv_slot_mapping=self.gpu_kv_slot_mapping,
#             host_kv_slot_mapping=self.host_kv_slot_mapping,
#             gpu_i_slot_mapping=None,
#             icache_positions=None,
#             icache_insert_metadata_list=self.icache_insert_metadata_list,
#             seq_lens=self.seq_lens,
#             context_lens=self.context_lens,
#             max_seq_len=max_prompt_len,
#             kv_block_tables=None,
#             recompute_slot_mapping=None,
#             buf_mapping=None,
#             gpu_i_block_gathering_table=None,
#             host_i_block_gathering_table=None,
#             request_ids=request_ids,
#             recompute_batch_size=0,  # there is no recompute in prefill.
#             num_recompute_blocks=0,
#             sids=sids,
#             host_sp_block_gathering_tables=None,
#         )
#         return basis


# class CaptureDecodeMetadataBasisFactory:
#     def __init__(
#         self,
#         block_size: int,
#         parallel_config: ParallelConfig,
#         after_profile: bool = True,
#         flag_compression: bool = False,
#     ):
#         self.block_size = block_size
#         self.parallel_config = parallel_config
#         self.after_profile = after_profile

#         self.recompute_batch_size = 0
#         self.num_recompute_blocks = 0
#         self.num_load_recompute_blocks = 0  # number of blocks to move from act_buf -> recompute_buf with reshape_and_caching kernel. counts excluding empty blocks.

#         # NOTE: variable representing the amount each recompute batch occupies in act_buf during decompression.
#         self.num_load_recompute_blocks_list = []

#         self.input_tokens: list[int] = []
#         self.input_positions: list[int] = []
#         self.gpu_kv_slot_mapping: list[int] = []
#         self.gpu_i_slot_mapping: list[int] = []
#         self.host_kv_slot_mapping: list[int] = []
#         self.seq_lens: list[int] = []
#         self.context_lens: list[int] = []
#         self.icache_insert_metadata_list: list[IndirectCacheInsertMetadata] = []

#         self.kv_block_tables: list[list[int]] = []
#         self.recompute_slot_mapping: list[int] = []
#         self.buf_mapping: list[list[int]] = []
#         self.icache_positions: list[int] = []
#         self.gpu_i_block_gathering_table: list[tuple[int, int]] = []
#         self.host_i_block_gathering_table: list[tuple[int, int]] = []

#         self.flag_compression = flag_compression
#         # num_layers -> [block_id, ...]
#         self.host_sp_block_gathering_table: list[list[int]] = []
#         # num_layers -> [num_used_sp_block_per_recompute_batch]
#         self.host_sp_block_offsets: list[list[int]] = []

#     def create(self, seq_group_metadata_list: list[SequenceGroupMetadata]):
#         next_recompute_buf_block_number = 0
#         request_ids: list[int] = []
#         sids: list[int] = []
#         icache_positions: list[int] = []
#         host_sp_block_gathering_tables: list[list[int]] = []
#         host_sp_block_offsets: list[list[int]] = []
#         host_sp_block_sids: list[int] = []

#         for batch_idx, seq_group_metadata in enumerate(seq_group_metadata_list):
#             assert not seq_group_metadata.is_prompt
#             sid = seq_group_metadata.sid
#             seq_id = seq_group_metadata.seq_ids[0]
#             request_ids.append(seq_group_metadata.request_id)
#             sids.append(seq_group_metadata.sid)

#             seq_data = seq_group_metadata.seq_data
#             generation_token = seq_data.get_last_token_id()
#             self.input_tokens.append(generation_token)

#             is_using_cp_cache = False
#             is_using_act_cache = False
#             is_using_host_kv_cache = False

#             if len(seq_group_metadata.block_tables.act_cache_positions) != 0:
#                 is_using_cp_cache = True
#                 is_using_act_cache = True
#             if (
#                 seq_group_metadata.block_tables.has_indirect_block
#                 and not is_using_act_cache
#             ):
#                 is_using_cp_cache = True
#                 is_using_host_kv_cache = True

#             if is_using_cp_cache:
#                 icache_insert_metadata = IndirectCacheInsertMetadata(
#                     self.recompute_batch_size,
#                     seq_group_metadata.request_id,
#                     seq_group_metadata.sid,
#                     start_token_idx=batch_idx,
#                 )

#                 # TODO: need to check this. check llama output and see how position goes in.
#                 if is_using_act_cache:
#                     icache_positions.extend(
#                         seq_group_metadata.block_tables.act_cache_positions
#                     )
#                     len_icache_positions = len(icache_positions)
#                     if (
#                         len_icache_positions > 0
#                         and len_icache_positions % self.block_size != 0
#                     ):
#                         for _ in range(
#                             self.block_size - len_icache_positions % self.block_size
#                         ):
#                             # seems like padding is needed for positions in llama?
#                             icache_positions.append(0)

#                 self.num_load_recompute_blocks_list.append(0)

#             seq_len = seq_data.get_len()
#             self.seq_lens.append(seq_len)

#             # NOTE: position is the position of this iter's input
#             # The position of the token to be created this time is seq_len.
#             position = seq_len - 1
#             self.input_positions.append(position)

#             context_len = seq_len - 1
#             self.context_lens.append(context_len)

#             kv_block_table: list[int] = []
#             buf_mapping: list[int] = []

#             for i, block in enumerate(seq_group_metadata.block_tables.blocks):
#                 physical_block_number = block.block_id

#                 # even when the block is empty, the token created in this iteration
#                 # needs to have metadata added to insert it.
#                 # if block.is_empty:
#                 #     continue

#                 if block.is_da_block:
#                     kv_block_table.append(physical_block_number)
#                     buf_id = 0 if block.cache_level == CacheLevel.GPU_KV_CACHE else 2
#                     buf_mapping.append(buf_id)

#                 else:
#                     # The reason for loading only when there's more than one token_id is,
#                     # when there's only one token_id, it hasn't entered the KV cache yet
#                     # because it's the stage of forwarding the token.
#                     if len(block.token_ids) > 1:
#                         # load only when the block is not empty.
#                         if block.is_gpu_block:
#                             # seems like dst, src?
#                             # WARNING: need to look carefully at variable names here.
#                             self.gpu_i_block_gathering_table.append(
#                                 (self.num_load_recompute_blocks, physical_block_number)
#                             )
#                         else:
#                             self.host_i_block_gathering_table.append(
#                                 (self.num_load_recompute_blocks, physical_block_number)
#                             )

#                         num_recompute_slot_mappings = 0
#                         if block.num_empty_slots == 0:
#                             # TODO: it would be good to utilize vllm's computed_tokens.
#                             # If it's the last token, the last slot is not put into recompute_buf.
#                             # If it's not the last token, put all block_size items.
#                             num_blocks = len(seq_group_metadata.block_tables.blocks)
#                             cond_last_block = i == num_blocks - 1
#                             cond_last_slot = (
#                                 i == num_blocks - 2
#                             ) and seq_group_metadata.block_tables.blocks[
#                                 num_blocks - 1
#                             ].is_empty
#                             if cond_last_block or cond_last_slot:
#                                 # when the last block is an icache block
#                                 num_recompute_slot_mappings = self.block_size - 1
#                             else:
#                                 num_recompute_slot_mappings = self.block_size
#                         else:
#                             num_recompute_slot_mappings = (
#                                 self.block_size - block.num_empty_slots - 1
#                             )

#                         for j in range(num_recompute_slot_mappings):
#                             self.recompute_slot_mapping.append(
#                                 next_recompute_buf_block_number * self.block_size + j
#                             )
#                         self.num_load_recompute_blocks += 1
#                         self.num_load_recompute_blocks_list[-1] += 1

#                     kv_block_table.append(next_recompute_buf_block_number)
#                     buf_mapping.append(1)

#                     next_recompute_buf_block_number += 1
#                     self.num_recompute_blocks += 1

#             len_recompute_slot_mapping = len(self.recompute_slot_mapping)
#             if (
#                 len_recompute_slot_mapping > 0
#                 and len_recompute_slot_mapping % self.block_size != 0
#             ):
#                 for _ in range(
#                     self.block_size - len_recompute_slot_mapping % self.block_size
#                 ):
#                     # because act -> recompute buf proceeds in block units
#                     # slot_mapping is also aligned in block units.
#                     self.recompute_slot_mapping.append(_PAD_SLOT_ID)

#             # the block here is created with tokens made in the previous iteration
#             # and points to the block where the KV vector will enter.
#             block = seq_group_metadata.block_tables.blocks[position // self.block_size]
#             physical_block_number = block.block_id
#             block_offset = position % self.block_size
#             if block.is_da_block:
#                 slot = physical_block_number * self.block_size + block_offset
#                 if block.is_gpu_block:
#                     self.gpu_kv_slot_mapping.append(slot)
#                     self.host_kv_slot_mapping.append(-1)
#                     self.gpu_i_slot_mapping.append(-1)
#                 else:
#                     self.gpu_kv_slot_mapping.append(-1)
#                     self.host_kv_slot_mapping.append(slot)
#                     self.gpu_i_slot_mapping.append(-1)

#             else:
#                 icache_insert_metadata.append(
#                     0, physical_block_number, block.cache_level, block_offset
#                 )
#                 recompute_buf_block_number = next_recompute_buf_block_number - 1

#                 slot = recompute_buf_block_number * self.block_size + block_offset
#                 self.gpu_kv_slot_mapping.append(-1)
#                 self.host_kv_slot_mapping.append(-1)
#                 self.gpu_i_slot_mapping.append(slot)

#             self.kv_block_tables.append(kv_block_table)
#             self.buf_mapping.append(buf_mapping)

#             if is_using_act_cache and self.flag_compression:
#                 num_layers = len(seq_group_metadata.sp_block_tables)
#                 for layer_idx, sp_block_table in enumerate(
#                     seq_group_metadata.sp_block_tables
#                 ):
#                     if len(host_sp_block_gathering_tables) <= layer_idx:
#                         host_sp_block_gathering_tables.append([])
#                         host_sp_block_offsets.append([0])
#                     sp_block_gathering_table = sp_block_table.get_block_ids()
#                     sp_block_offsets = host_sp_block_offsets[layer_idx][-1] + len(
#                         sp_block_gathering_table
#                     )
#                     host_sp_block_gathering_tables[layer_idx].extend(
#                         sp_block_gathering_table
#                     )
#                     host_sp_block_offsets[layer_idx].append(sp_block_offsets)
#                 host_sp_block_sids.append(sid)

#             if is_using_cp_cache:
#                 self.icache_insert_metadata_list.append(icache_insert_metadata)
#                 self.recompute_batch_size += 1

#         basis = CaptureMetadataBasis(
#             num_reqs=len(self.seq_lens),
#             is_prompt=False,
#             input_tokens=self.input_tokens,
#             input_positions=self.input_positions,
#             gpu_kv_slot_mapping=self.gpu_kv_slot_mapping,
#             gpu_i_slot_mapping=self.gpu_i_slot_mapping,
#             host_kv_slot_mapping=self.host_kv_slot_mapping,
#             icache_positions=icache_positions,
#             icache_insert_metadata_list=self.icache_insert_metadata_list,
#             seq_lens=self.seq_lens,
#             context_lens=self.context_lens,
#             max_seq_len=max(self.seq_lens),
#             kv_block_tables=self.kv_block_tables,
#             recompute_slot_mapping=self.recompute_slot_mapping,
#             request_ids=request_ids,
#             buf_mapping=self.buf_mapping,
#             gpu_i_block_gathering_table=self.gpu_i_block_gathering_table,
#             host_i_block_gathering_table=self.host_i_block_gathering_table,
#             recompute_batch_size=self.recompute_batch_size,
#             num_recompute_blocks=self.num_recompute_blocks,
#             num_load_recompute_blocks=self.num_load_recompute_blocks,
#             num_load_recompute_blocks_list=self.num_load_recompute_blocks_list,
#             sids=sids,
#             host_sp_block_gathering_tables=host_sp_block_gathering_tables,
#             host_sp_block_offsets=host_sp_block_offsets,
#             host_sp_block_sids=host_sp_block_sids,
#         )
#         return basis


# class CaptureMetadata:
#     """Metadata for input sequences. Used in PagedAttention.

#     Args:
#         prompt_lens: Lengths of prompts.
#         slot_mapping: The address to write the new KV to of each token.
#         slot_mapping: The address (host memory) to write the new KV to of each token.
#         max_context_len: The maximum context length.
#         context_lens: the length of attention context for each sequence.
#         recompute_slot_mapping: indicates which slot in recompute buf to store the input.
#         i_slot_mapping: slot_mapping for storing the resulting k and v in recompute_buf when creating tokens to be stored in i cache. aligned to len=1.
#     """

#     def __init__(
#         self,
#         is_prompt: bool,
#         gpu_kv_slot_mapping: torch.Tensor,
#         host_kv_slot_mapping: torch.Tensor,
#         seq_lens: Optional[torch.Tensor],
#         seq_lens_list: list[int],
#         context_lens: Optional[torch.Tensor],
#         max_seq_len: Optional[int],
#         use_cuda_graph: bool,
#         max_icache_context_blocked_len: int = None,
#         kv_block_tables: Optional[torch.Tensor] = None,
#         icache_insert_metadata_list: Optional[list[IndirectCacheInsertMetadata]] = None,
#         icache_positions: Optional[torch.Tensor] = None,
#         recompute_slot_mapping: Optional[torch.Tensor] = None,
#         buf_mapping: Optional[torch.Tensor] = None,
#         gpu_i_slot_mapping: Optional[torch.Tensor] = None,
#         gpu_i_block_gathering_table: Optional[list] = None,
#         host_i_block_gathering_table: Optional[list] = None,
#         request_ids: Optional[list[int]] = None,
#         recompute_batch_size: int = 0,
#         num_recompute_blocks: int = 0,
#         attn_bias: list[AttentionBias] = None,
#         num_load_recompute_blocks: int = 0,
#         num_load_recompute_blocks_list: int = 0,
#         sids: list[int] = None,
#         host_sp_block_gathering_tables: list[torch.Tensor] = None,
#         host_sp_block_offsets: Optional[list[list[int]]] = None,
#         host_sp_block_sids: torch.Tensor = None,
#     ) -> None:
#         self.is_prompt = is_prompt
#         self.max_seq_len = max_seq_len
#         self.gpu_kv_slot_mapping = gpu_kv_slot_mapping
#         self.host_kv_slot_mapping = host_kv_slot_mapping
#         # TODO: decide whether context_lens is a list or tensor here
#         self.seq_lens = seq_lens
#         self.seq_lens_list = seq_lens_list
#         self.context_lens = context_lens
#         self.use_cuda_graph = use_cuda_graph
#         self.max_icache_context_blocked_len = max_icache_context_blocked_len
#         self.icache_insert_metadata_list = icache_insert_metadata_list
#         self.icache_positions = icache_positions
#         self.kv_block_tables = kv_block_tables
#         self.recompute_slot_mapping = (
#             recompute_slot_mapping  # batch_idx -> [recompute buf block_number]
#         )
#         self.buf_mapping = buf_mapping
#         self.gpu_i_slot_mapping = gpu_i_slot_mapping
#         self.gpu_i_block_gathering_table = gpu_i_block_gathering_table
#         self.host_i_block_gathering_table = host_i_block_gathering_table
#         self.request_ids = request_ids
#         self.recompute_batch_size = recompute_batch_size
#         self.num_recompute_blocks = num_recompute_blocks
#         self.attn_bias = attn_bias
#         self.num_load_recompute_blocks = num_load_recompute_blocks
#         self.num_load_recompute_blocks_list = num_load_recompute_blocks_list
#         self.sids = sids

#         # layer_idx -> [block_id, ...]
#         self.host_sp_block_gathering_tables = host_sp_block_gathering_tables
#         self.host_sp_block_offsets = host_sp_block_offsets
#         self.host_sp_block_sids = host_sp_block_sids

#     @staticmethod
#     def from_basis(
#         cmb: CaptureMetadataBasis,
#         device: str,
#     ) -> tuple[torch.Tensor, torch.Tensor, "CaptureMetadata"]:
#         if cmb.is_prefill:
#             max_prompt_len = cmb.max_seq_len

#             # NOTE: there is no padding since vllm 0.4.2.
#             input_tokens = torch.tensor(
#                 cmb.input_tokens, dtype=torch.long, device=device
#             )
#             input_positions = torch.tensor(
#                 cmb.input_positions, dtype=torch.long, device=device
#             )
#             gpu_kv_slot_mapping = torch.tensor(
#                 cmb.gpu_kv_slot_mapping, dtype=torch.long, device=device
#             )
#             host_kv_slot_mapping = torch.tensor(
#                 cmb.host_kv_slot_mapping, dtype=torch.long, device=device
#             )

#             seq_lens = torch.tensor(cmb.seq_lens, dtype=torch.int, device=device)
#             context_lens = torch.tensor(
#                 cmb.context_lens, dtype=torch.int, device=device
#             )

#             capture_metadata = CaptureMetadata(
#                 is_prompt=True,
#                 gpu_kv_slot_mapping=gpu_kv_slot_mapping,
#                 host_kv_slot_mapping=host_kv_slot_mapping,
#                 gpu_i_slot_mapping=None,
#                 max_seq_len=max_prompt_len,
#                 seq_lens=seq_lens,
#                 seq_lens_list=cmb.seq_lens,
#                 context_lens=context_lens,
#                 kv_block_tables=None,
#                 recompute_slot_mapping=None,
#                 use_cuda_graph=False,
#                 icache_insert_metadata_list=cmb.icache_insert_metadata_list,
#                 request_ids=cmb.request_ids,
#                 sids=cmb.sids,
#                 host_sp_block_gathering_tables=None,
#                 host_sp_block_offsets=None,
#             )

#             return input_tokens, input_positions, capture_metadata

#         else:
#             max_seq_len = cmb.max_seq_len
#             # max_block_len is the maximum number of blocks used in this decode
#             max_block_len = 0
#             for kv_block_table in cmb.kv_block_tables:
#                 max_block_len = max(max_block_len, len(kv_block_table))

#             # NOTE: there is no padding since vllm 0.4.2.
#             input_tokens = torch.tensor(
#                 cmb.input_tokens, dtype=torch.long, device=device
#             )
#             input_positions = torch.tensor(
#                 cmb.input_positions, dtype=torch.long, device=device
#             )
#             gpu_kv_slot_mapping = torch.tensor(
#                 cmb.gpu_kv_slot_mapping, dtype=torch.long, device=device
#             )
#             host_kv_slot_mapping = torch.tensor(
#                 cmb.host_kv_slot_mapping, dtype=torch.long, device=device
#             )
#             gpu_i_slot_mapping = torch.tensor(
#                 cmb.gpu_i_slot_mapping, dtype=torch.long, device=device
#             )

#             seq_lens = torch.tensor(cmb.seq_lens, dtype=torch.int, device=device)
#             context_lens = torch.tensor(
#                 cmb.context_lens, dtype=torch.int, device=device
#             )
#             buf_mapping = make_tensor_with_pad(
#                 cmb.buf_mapping,
#                 max_block_len,
#                 pad=_PAD_SLOT_ID,
#                 dtype=torch.int,
#                 device=device,
#             )
#             # (outdated) positions passes a padded tensor when putting rotary_embedding
#             # so pad with blocked_len.
#             # WARNING: check how llama receives positions.
#             icache_positions = make_tensor_with_pad(
#                 [cmb.icache_positions],  # wrap as a 2D tensor.
#                 len(cmb.icache_positions),  # TODO: check if there's a bug
#                 pad=0,
#                 dtype=torch.long,
#                 device=device,
#             )
#             kv_block_tables = make_tensor_with_pad(
#                 cmb.kv_block_tables,
#                 max_block_len,
#                 pad=0,
#                 dtype=torch.int,
#                 device=device,
#             )
#             recompute_slot_mapping = torch.tensor(
#                 cmb.recompute_slot_mapping, dtype=torch.long, device=device
#             )

#             # NOTE: For loading sp blocks
#             host_sp_block_gathering_tables: list[torch.Tensor] = []
#             host_sp_block_offsets: list[list[int]] = cmb.host_sp_block_offsets
#             for layer_idx in range(len(host_sp_block_offsets)):
#                 host_sp_block_gathering_tables.append(
#                     torch.tensor(
#                         cmb.host_sp_block_gathering_tables[layer_idx], device="cpu"
#                     )
#                 )
#             host_sp_block_sids = torch.tensor(cmb.host_sp_block_sids, device="cpu")

#             capture_metadata = CaptureMetadata(
#                 is_prompt=False,
#                 gpu_kv_slot_mapping=gpu_kv_slot_mapping,
#                 host_kv_slot_mapping=host_kv_slot_mapping,
#                 gpu_i_slot_mapping=gpu_i_slot_mapping,
#                 gpu_i_block_gathering_table=cmb.gpu_i_block_gathering_table,
#                 host_i_block_gathering_table=cmb.host_i_block_gathering_table,
#                 max_seq_len=max_seq_len,
#                 seq_lens=seq_lens,
#                 seq_lens_list=cmb.seq_lens,
#                 context_lens=context_lens,
#                 kv_block_tables=kv_block_tables,
#                 recompute_slot_mapping=recompute_slot_mapping,
#                 use_cuda_graph=False,
#                 icache_insert_metadata_list=cmb.icache_insert_metadata_list,
#                 icache_positions=icache_positions,
#                 buf_mapping=buf_mapping,
#                 request_ids=cmb.request_ids,
#                 recompute_batch_size=cmb.recompute_batch_size,
#                 num_recompute_blocks=cmb.num_recompute_blocks,
#                 num_load_recompute_blocks=cmb.num_load_recompute_blocks,
#                 num_load_recompute_blocks_list=cmb.num_load_recompute_blocks_list,
#                 sids=cmb.sids,
#                 host_sp_block_gathering_tables=host_sp_block_gathering_tables,
#                 host_sp_block_offsets=host_sp_block_offsets,
#                 host_sp_block_sids=host_sp_block_sids,
#             )

#             return input_tokens, input_positions, capture_metadata

#     def get_indirect_batch_size(self) -> int:
#         return self.recompute_batch_size

#     def has_indirect(self):
#         return self.get_indirect_batch_size() > 0

#     def __repr__(self) -> str:
#         return (
#             "InputMetadata("
#             f"is_prompt={self.is_prompt}, "
#             f"max_context_len={self.max_seq_len}, "
#             f"slot_mapping={self.ugp_kv_slot_mapping}, "
#             f"i_slot_mapping={self.gpu_i_slot_mapping}, "
#             f"context_lens={self.seq_lens}, "
#             f"kv_block_tables={self.kv_block_tables}, "
#             f"i_block_mapping={self.recompute_slot_mapping}, "
#             f"buf_mapping={self.buf_mapping}, "
#             f"input_cache_metadata_list={self.icache_insert_metadata_list}, "
#             f"use_cuda_graph={self.use_cuda_graph}), "
#             f"recompute_batch_size={self.recompute_batch_size}, "
#             f"num_recompute_blocks={self.num_recompute_blocks}, "
#         )
