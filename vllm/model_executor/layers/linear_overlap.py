from abc import abstractmethod
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm.capture_constant import CaptureConstant
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.kvcontrol import *
from vllm.control import *
from vllm.types import *

logger = init_logger(__name__)


def adjust_marlin_shard(param, shard_size, shard_offset):
    marlin_tile_size = getattr(param, "marlin_tile_size", None)
    if marlin_tile_size is None:
        return shard_size, shard_offset

    return shard_size * marlin_tile_size, shard_offset * marlin_tile_size


class LinearOverlapMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

    @abstractmethod
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        is_host_side: bool = None,
        **extra_weight_attrs,
    ):
        """Create weights for a linear layer.
           The weights will be set as attributes of the layer.

        Args:
            layer: The layer that is using the LinearMethodBase factory.
            input_size_per_partition: Size of the weight input dim on rank X.
            output_partition_sizes: Sizes of the output dim of each logical
                weight on rank X. E.g., output_partition_sizes for QKVLinear
                is a list contains the width of Wq, Wk, Wv on rank X.
            input_size: Size of the input dim of the weight across all ranks.
            output_size: Size of the output dim of the weight across all ranks.
            params_dtype: Datatype of the parameters.
        """
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the weights in layer to the input tensor.

        Expects create_weights to have been called before on the layer."""
        raise NotImplementedError


class UnquantizedLinearOverlapMethod(LinearOverlapMethodBase):
    """Linear method without quantization.

    Args:
        separate_bias_add: If true, add bias separately after matrix
                           multiplication.
    """

    def __init__(self, separate_bias_add: bool = False):
        self.separate_bias_add = separate_bias_add

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        is_host_side: bool = None,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)

        if is_host_side is None:
            const = CaptureConstant()
            if const.capture_config.flag_all_weight_on_host:
                self.is_host_side = True
            else:
                if const.flag_init_weight_on_gpu:
                    self.is_host_side = False
                else:
                    self.is_host_side = True
        else:
            self.is_host_side = is_host_side
        device = torch.device("cpu") if self.is_host_side else torch.device("cuda")
        pin_memory = self.is_host_side

        weight = Parameter(
            torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=params_dtype,
                device=device,
                pin_memory=pin_memory,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        curr_layer: int = None,
        forward_type: LinearForwardType = LinearForwardType.OTHER,
    ) -> torch.Tensor:
        kv_start_col = KVControl().kv_start_col
        hct = HeteroControl()

        if hct.is_gpu_wgt(curr_layer) or forward_type == LinearForwardType.OTHER:
            weight = layer.weight

            if forward_type == LinearForwardType.KV:
                weight = weight[kv_start_col:]
                if bias is not None:
                    bias = bias[kv_start_col:]

        else:
            wgt_buf: HeteroModelLayer = hct.get_curr_wgt_buf(curr_layer)
            match forward_type:
                case LinearForwardType.QKV:
                    weight = wgt_buf.w_qkv.tensor
                    if (wgt_buf.b_qkv is not None) and (bias is not None):
                        bias = wgt_buf.b_qkv.tensor

                case LinearForwardType.KV:
                    weight = wgt_buf.w_qkv.tensor[kv_start_col:, :]
                    if (wgt_buf.b_qkv is not None) and (bias is not None):
                        bias = wgt_buf.b_qkv.tensor[kv_start_col:]

                case LinearForwardType.PROJ:
                    weight = wgt_buf.w_o.tensor
                    if (wgt_buf.b_o is not None) and (bias is not None):
                        bias = wgt_buf.b_o.tensor

                case LinearForwardType.GATE_UP:
                    weight = wgt_buf.w_gate_up.tensor
                    if (wgt_buf.b_gate_up is not None) and (bias is not None):
                        bias = wgt_buf.b_gate_up.tensor

                case LinearForwardType.DOWN:
                    weight = wgt_buf.w_down.tensor
                    if (wgt_buf.b_down is not None) and (bias is not None):
                        bias = wgt_buf.b_down.tensor

        if forward_type == LinearForwardType.KV:
            num_recompute_tokens = x.shape[0] * x.shape[1]
            ## >>> shlee (Here, the shape must be adjusted to 2D to generate valid KV)
            x = x.view(num_recompute_tokens, -1)
            if self.separate_bias_add:
                if bias:
                    F.linear(x, weight, out=hct.r_kv_pad[:num_recompute_tokens])
                    hct.r_kv_pad += bias
                    return hct.r_kv_pad[:num_recompute_tokens]
                F.linear(x, weight, out=hct.r_kv_pad[:num_recompute_tokens])
                return hct.r_kv_pad[:num_recompute_tokens]

            F.linear(x, weight, bias, out=hct.r_kv_pad[:num_recompute_tokens])
            return hct.r_kv_pad[:num_recompute_tokens]

        if self.separate_bias_add:
            if bias is not None:
                return F.linear(x, weight) + bias
            return F.linear(x, weight)

        # if (
        #     KVControl().curr_iter == 1
        #     # and curr_layer == 0
        #     and WorkerControl().after_profile
        # ):
        #     match forward_type:
        #         case LinearForwardType.QKV:
        #             print(
        #                 f"QKV wgt equal: {torch.equal(hct.params[curr_layer].w_qkv.tensor, weight.to('cpu'))}"
        #             )
        #             if bias is not None:
        #                 print(
        #                     f"QKV bias equal: {torch.equal(hct.params[curr_layer].b_qkv.tensor, bias.to('cpu'))}"
        #                 )

        #         case LinearForwardType.KV:
        #             print(
        #                 f"KV wgt equal: {torch.equal(hct.params[curr_layer].w_qkv.tensor, weight.to('cpu'))}"
        #             )
        #             if bias is not None:
        #                 print(
        #                     f"KV bias equal: {torch.equal(hct.params[curr_layer].b_qkv.tensor, bias.to('cpu'))}"
        #                 )

        #         case LinearForwardType.PROJ:
        #             print(
        #                 f"PROJ wgt equal: {torch.equal(hct.params[curr_layer].w_o.tensor, weight.to('cpu'))}"
        #             )
        #             if bias is not None:
        #                 print(
        #                     f"PROJ bias equal: {torch.equal(hct.params[curr_layer].b_o.tensor, bias.to('cpu'))}"
        #                 )

        #         case LinearForwardType.GATE_UP:
        #             print(
        #                 f"GATE_UP wgt equal: {torch.equal(hct.params[curr_layer].w_gate_up.tensor, weight.to('cpu'))}"
        #             )
        #             if bias is not None:
        #                 print(
        #                     f"GATE_UP bias equal: {torch.equal(hct.params[curr_layer].b_gate_up.tensor, bias.to('cpu'))}"
        #                 )

        #         case LinearForwardType.DOWN:
        #             print(
        #                 f"DOWN wgt equal: {torch.equal(hct.params[curr_layer].w_down.tensor, weight.to('cpu'))}"
        #             )
        #             if bias is not None:
        #                 print(
        #                     f"DOWN bias equal: {torch.equal(hct.params[curr_layer].b_down.tensor, bias.to('cpu'))}"
        #                 )

        return F.linear(x, weight, bias)


class LinearOverlapBase(torch.nn.Module):
    """Base linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        is_host_side: bool = None,
    ):
        super().__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.skip_bias_add = skip_bias_add
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        if quant_config is None:
            self.quant_method: Optional[QuantizeMethodBase] = (
                UnquantizedLinearOverlapMethod()
            )
        else:
            self.quant_method = quant_config.get_quant_method(self)

        if is_host_side is None:
            const = CaptureConstant()
            if const.capture_config.flag_all_weight_on_host:
                self.is_host_side = True
            else:
                if const.flag_init_weight_on_gpu:
                    self.is_host_side = False
                else:
                    self.is_host_side = True
        else:
            self.is_host_side = is_host_side

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinearOverlap(LinearOverlapBase):
    """Replicated linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        is_host_side: bool = None,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__(
            input_size, output_size, skip_bias_add, params_dtype, quant_config
        )

        if is_host_side is None:
            const = CaptureConstant()
            if const.capture_config.flag_all_weight_on_host:
                self.is_host_side = True
            else:
                if const.flag_init_weight_on_gpu:
                    self.is_host_side = False
                else:
                    self.is_host_side = True
        else:
            self.is_host_side = is_host_side

        # All the linear layer supports quant method.
        assert self.quant_method is not None
        self.quant_method.create_weights(
            self,
            self.input_size,
            [self.output_size],
            self.input_size,
            self.output_size,
            self.params_dtype,
            self.is_host_side,
        )

        if bias:
            device = torch.device("cpu") if self.is_host_side else torch.device("cuda")
            self.bias = Parameter(
                torch.empty(
                    self.output_size,
                    dtype=self.params_dtype,
                    device=device,
                    pin_memory=self.is_host_side,
                )
            )
            set_weight_attrs(self.bias, {"output_dim": 0})
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        curr_layer: int = None,
        forward_type: LinearForwardType = LinearForwardType.OTHER,
    ) -> torch.Tensor:
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None
        output = self.quant_method.apply(self, x, bias, curr_layer, forward_type)
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def extra_repr(self) -> str:
        s = f"in_features={self.input_size}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        return s


class ColumnParallelLinearOverlap(LinearOverlapBase):
    """Linear layer with column parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its second dimension as A = [A_1, ..., A_p].

    Args:
        input_size: first dimension of matrix A.
        output_size: second dimension of matrix A.
        bias: If true, add bias.
        gather_output: If true, call all-gather on output and make Y available
                       to all GPUs, otherwise, every GPU will have its output
                       which is Y_i = XA_i
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        output_sizes: list of output sizes packed into one output, like for QKV
                       the list would be size 3.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        output_sizes: Optional[List[int]] = None,
        is_host_side=None,
    ):
        super().__init__(
            input_size, output_size, skip_bias_add, params_dtype, quant_config
        )

        self.gather_output = gather_output

        # Divide the weight matrix along the last dimension.
        tp_size = get_tensor_model_parallel_world_size()
        self.output_size_per_partition = divide(output_size, tp_size)
        if output_sizes is None:
            output_sizes = [output_size]
        # All the linear layer supports quant method.
        assert self.quant_method is not None
        self.quant_method.create_weights(
            self,
            self.input_size,
            [x // tp_size for x in output_sizes],
            self.input_size,
            self.output_size,
            self.params_dtype,
            weight_loader=self.weight_loader,
        )
        if bias:
            device = torch.device("cpu") if self.is_host_side else torch.device("cuda")
            self.bias = Parameter(
                torch.empty(
                    self.output_size_per_partition,
                    dtype=params_dtype,
                    device=device,
                    pin_memory=self.is_host_side,
                )
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

        if is_host_side is None:
            const = CaptureConstant()
            if const.capture_config.flag_all_weight_on_host:
                self.is_host_side = True
            else:
                if const.flag_init_weight_on_gpu:
                    self.is_host_side = False
                else:
                    self.is_host_side = True
        else:
            self.is_host_side = is_host_side

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        # Special case for Fp8 scales.
        fp8_scales_shard_indexer = getattr(param, "fp8_scales_shard_indexer", None)

        tp_rank = get_tensor_model_parallel_rank()
        output_dim = getattr(param, "output_dim", None)
        param_data = param.data
        if output_dim is not None:
            shard_size = param_data.shape[output_dim]
            start_idx = tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        # Special case for Fp8 scales.
        elif fp8_scales_shard_indexer is not None:
            param_data, loaded_weight = fp8_scales_shard_indexer(
                param_data, loaded_weight, shard_id=0
            )

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)

    def forward(
        self,
        input_,
        curr_layer: int = None,
        forward_type: LinearForwardType = LinearForwardType.OTHER,
    ):
        bias = self.bias if not self.skip_bias_add else None

        if not HeteroControl().is_gpu_wgt(curr_layer):
            match forward_type:
                case LinearForwardType.QKV:
                    wgt_buf: HeteroModelLayer = HeteroControl().get_curr_wgt_buf(
                        curr_layer
                    )
                    bias = wgt_buf.b_qkv.tensor

                case LinearForwardType.KV:
                    wgt_buf: HeteroModelLayer = HeteroControl().get_curr_wgt_buf(
                        curr_layer
                    )
                    bias = wgt_buf.b_qkv.tensor[KVControl().kv_start_col]

        # Matrix multiply.
        assert self.quant_method is not None
        # TODO: Verify if bias load is not needed here
        output_parallel = self.quant_method.apply(
            self, input_, bias, curr_layer=curr_layer, forward_type=forward_type
        )
        if self.gather_output:
            # All-gather across the partitions.
            output = tensor_model_parallel_all_gather(output_parallel)
        else:
            output = output_parallel
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def extra_repr(self) -> str:
        s = f"in_features={self.input_size}"
        s += f", output_features={self.output_size_per_partition}"
        s += f", bias={self.bias is not None}"
        s += f", tp_size={get_tensor_model_parallel_world_size()}"
        s += f", gather_output={self.gather_output}"
        return s


class MergedColumnParallelLinearOverlap(ColumnParallelLinearOverlap):
    """Packed linear layers with column parallelism.

    Similar to ColumnParallelLinear, but the weight matrix is concatenated
    along the output dimension. When the weight matrix is loaded, the
    different partitions are sharded separately.

    Args:
        input_size: input dimension of the linear layer.
        output_sizes: list of output dimensions of the linear layer.
        bias: If true, add bias.
        gather_output: If true, call all-gather on output and make the output
                       available to all GPUs, otherwise, every GPU will have
                       its own output.
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        is_host_side: bool = None,
    ):
        self.output_sizes = output_sizes
        tp_size = get_tensor_model_parallel_world_size()
        assert all(output_size % tp_size == 0 for output_size in output_sizes)
        super().__init__(
            input_size,
            sum(output_sizes),
            bias,
            gather_output,
            skip_bias_add,
            params_dtype,
            quant_config,
            self.output_sizes,
            is_host_side,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Optional[int] = None,
    ):

        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        # Special case for AQLM codebooks.
        is_metadata = getattr(param, "is_metadata", False)
        # Special case for Fp8 scales.
        fp8_scales_shard_indexer = getattr(param, "fp8_scales_shard_indexer", None)

        if loaded_shard_id is None:
            # Loaded weight is already packed.
            if output_dim is None:
                assert param_data.shape == loaded_weight.shape
                param_data.copy_(loaded_weight)
                return
            current_shard_offset = 0
            shard_offsets = []
            for i, output_size in enumerate(self.output_sizes):
                shard_offsets.append((i, current_shard_offset, output_size))
                current_shard_offset += output_size
            packed_dim = getattr(param, "packed_dim", None)
            for shard_id, shard_offset, shard_size in shard_offsets:
                # Special case for Quantization.
                # If quantized, we need to adjust the offset and size to account
                # for the packing.
                if packed_dim == output_dim:
                    shard_size = shard_size // param.pack_factor
                    shard_offset = shard_offset // param.pack_factor
                    # Special case for Marlin.
                    shard_size, shard_offset = adjust_marlin_shard(
                        param, shard_size, shard_offset
                    )

                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, shard_offset, shard_size
                )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        assert loaded_shard_id < len(self.output_sizes)
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        if output_dim is not None:
            shard_offset = sum(self.output_sizes[:loaded_shard_id]) // tp_size
            shard_size = self.output_sizes[loaded_shard_id] // tp_size
            # Special case for quantization.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            packed_dim = getattr(param, "packed_dim", None)
            if packed_dim == output_dim:
                shard_size = shard_size // param.pack_factor
                shard_offset = shard_offset // param.pack_factor
                # Special case for Marlin.
                shard_size, shard_offset = adjust_marlin_shard(
                    param, shard_size, shard_offset
                )

            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            start_idx = tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        # Special case for AQLM codebooks.
        elif is_metadata:
            # metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            shard_offset = loaded_shard_id * shard_size
            param_data = param_data.narrow(0, shard_offset, shard_size)
        # Special case for Fp8 scales.
        elif fp8_scales_shard_indexer is not None:
            param_data, loaded_weight = fp8_scales_shard_indexer(
                param_data, loaded_weight, loaded_shard_id
            )

        else:
            ignore_warning = getattr(param, "ignore_warning", False)
            if not ignore_warning:
                logger.warning(
                    "Loading a weight without `output_dim` attribute in "
                    "MergedColumnParallelLinear, assume the weight is "
                    "the same for all partitions."
                )
        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)


class QKVParallelLinearOverlap(ColumnParallelLinearOverlap):
    """Linear layers for the attention's QKV transformation.

    Linear layers for the linear transformation of the query, key, and value
    vectors in the attention layer. The weight matrix is concatenated along
    the output dimension. The layer is parallelized along the head dimension.
    When the number of key/value heads is smaller than the number of query
    heads (e.g., multi-query/grouped-query attention), the key/value head may
    be replicated while the query heads are partitioned.

    Args:
        hidden_size: input hidden state size of the transformer.
        head_size: size of each attention head.
        total_num_heads: total number of attention query heads.
        total_num_kv_heads: total number of attention key/value heads. If
                            None, assume total_num_kv_heads = total_num_heads.
        bias: If true, add bias.
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: Optional[int] = None,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        is_host_side: bool = None,
    ):
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.total_num_heads = total_num_heads
        if total_num_kv_heads is None:
            total_num_kv_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        # Divide the weight matrix along the last dimension.
        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = divide(self.total_num_heads, tp_size)
        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        input_size = self.hidden_size
        output_size = (
            (self.num_heads + 2 * self.num_kv_heads) * tp_size * self.head_size
        )
        output_sizes = [
            self.num_heads * tp_size * self.head_size,
            self.num_kv_heads * tp_size * self.head_size,
            self.num_kv_heads * tp_size * self.head_size,
        ]

        if is_host_side is None:
            const = CaptureConstant()
            if const.capture_config.flag_all_weight_on_host:
                self.is_host_side = True
            else:
                if const.flag_init_weight_on_gpu:
                    self.is_host_side = False
                else:
                    self.is_host_side = True
        else:
            self.is_host_side = is_host_side

        super().__init__(
            input_size,
            output_size,
            bias,
            False,
            skip_bias_add,
            params_dtype,
            quant_config,
            output_sizes,
            self.is_host_side,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Optional[str] = None,
    ):
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        # Special case for AQLM codebooks.
        is_metadata = getattr(param, "is_metadata", False)
        # Special case for Fp8 scales.
        fp8_scales_shard_indexer = getattr(param, "fp8_scales_shard_indexer", None)

        if loaded_shard_id is None:
            # Loaded weight is already packed.
            if output_dim is None:
                assert param_data.shape == loaded_weight.shape
                param_data.copy_(loaded_weight)
                return
            shard_offsets = [
                # (shard_id, shard_offset, shard_size)
                ("q", 0, self.total_num_heads * self.head_size),
                (
                    "k",
                    self.total_num_heads * self.head_size,
                    self.total_num_kv_heads * self.head_size,
                ),
                (
                    "v",
                    (self.total_num_heads + self.total_num_kv_heads) * self.head_size,
                    self.total_num_kv_heads * self.head_size,
                ),
            ]
            packed_dim = getattr(param, "packed_dim", None)
            for shard_id, shard_offset, shard_size in shard_offsets:
                # Special case for Quantized Weights.
                # If quantized, we need to adjust the offset and size to account
                # for the packing.
                if packed_dim == output_dim:
                    shard_size = shard_size // param.pack_factor
                    shard_offset = shard_offset // param.pack_factor

                    # Special case for Marlin.
                    shard_size, shard_offset = adjust_marlin_shard(
                        param, shard_size, shard_offset
                    )

                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, shard_offset, shard_size
                )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        tp_rank = get_tensor_model_parallel_rank()
        assert loaded_shard_id in ["q", "k", "v"]
        if output_dim is not None:
            if loaded_shard_id == "q":
                shard_offset = 0
                shard_size = self.num_heads * self.head_size
            elif loaded_shard_id == "k":
                shard_offset = self.num_heads * self.head_size
                shard_size = self.num_kv_heads * self.head_size
            elif loaded_shard_id == "v":
                shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
                shard_size = self.num_kv_heads * self.head_size
            # Special case for Quantized Weights.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            packed_dim = getattr(param, "packed_dim", None)
            if packed_dim == output_dim:
                shard_size = shard_size // param.pack_factor
                shard_offset = shard_offset // param.pack_factor

                # Special case for Marlin.
                shard_size, shard_offset = adjust_marlin_shard(
                    param, shard_size, shard_offset
                )

            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            if loaded_shard_id == "q":
                shard_id = tp_rank
            else:
                shard_id = tp_rank // self.num_kv_head_replicas
            start_idx = shard_id * shard_size
            loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        # Special case for for AQLM codebooks.
        elif is_metadata:
            # metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            shard_index = ["q", "k", "v"].index(loaded_shard_id)
            param_data = param_data.narrow(0, shard_index * shard_size, shard_size)
        # Special case for Fp8 scales.
        elif fp8_scales_shard_indexer is not None:
            param_data, loaded_weight = fp8_scales_shard_indexer(
                param_data, loaded_weight, loaded_shard_id
            )
        else:
            ignore_warning = getattr(param, "ignore_warning", False)
            if not ignore_warning:
                logger.warning(
                    "Loading a weight without `output_dim` attribute in "
                    "QKVParallelLinear, assume the weight is the same "
                    "for all partitions."
                )
        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)


class RowParallelLinearOverlap(LinearOverlapBase):
    """Linear layer with row parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its first dimension and X along its second dimension as:
               -   -
              | A_1 |
              | .   |
          A = | .   |        X = [X_1, ..., X_p]
              | .   |
              | A_p |
               -   -
    Arguments:
        input_size: first dimension of matrix A.
        output_size: second dimension of matrix A.
        bias: If true, add bias. Note that bias is not parallelized.
        input_is_parallel: If true, we assume that the input is already
                           split across the GPUs and we do not split
                           again.
        skip_bias_add: This was added to enable performance optimization where
                       bias can be fused with other element-wise operations.
                       We skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        skip_bias_add: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        reduce_results: bool = True,
        quant_config: Optional[QuantizationConfig] = None,
        is_host_side: bool = None,
    ):

        if is_host_side is None:
            const = CaptureConstant()
            if const.capture_config.flag_all_weight_on_host:
                self.is_host_side = True
            else:
                if const.flag_init_weight_on_gpu:
                    self.is_host_side = False
                else:
                    self.is_host_side = True
        else:
            self.is_host_side = is_host_side

        super().__init__(
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            self.is_host_side,
        )

        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results

        # Divide the weight matrix along the last dimension.
        self.tp_size = get_tensor_model_parallel_world_size()
        self.input_size_per_partition = divide(input_size, self.tp_size)
        # All the linear layer supports quant method.
        assert self.quant_method is not None
        self.quant_method.create_weights(
            self,
            self.input_size_per_partition,
            [self.output_size],
            self.input_size,
            self.output_size,
            self.params_dtype,
            weight_loader=self.weight_loader,
        )

        if not reduce_results and (bias and not skip_bias_add):
            raise ValueError(
                "When not reduce the results, adding bias to the "
                "results can lead to incorrect results"
            )

        if bias:
            device = torch.device("cpu") if self.is_host_side else torch.device("cuda")
            self.bias = Parameter(
                torch.empty(
                    self.output_size,
                    dtype=params_dtype,
                    device=device,
                    pin_memory=self.is_host_side,
                )
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        # Special case for Fp8 scales.
        fp8_scales_shard_indexer = getattr(param, "fp8_scales_shard_indexer", None)

        tp_rank = get_tensor_model_parallel_rank()
        input_dim = getattr(param, "input_dim", None)
        param_data = param.data
        if input_dim is not None:
            shard_size = param_data.shape[input_dim]
            start_idx = tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(input_dim, start_idx, shard_size)
        # Special case for Fp8 scales.
        elif fp8_scales_shard_indexer is not None:
            param_data, loaded_weight = fp8_scales_shard_indexer(
                param_data, loaded_weight, shard_id=0
            )

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)

    def forward(
        self,
        input_,
        curr_layer: int = None,
        forward_type: LinearForwardType = LinearForwardType.OTHER,
    ):
        # Set up backprop all-reduce.
        if self.input_is_parallel:
            input_parallel = input_
        else:
            tp_rank = get_tensor_model_parallel_rank()
            splitted_input = split_tensor_along_last_dim(
                input_, num_partitions=self.tp_size
            )
            input_parallel = splitted_input[tp_rank].contiguous()

        # Matrix multiply.
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(
            self, input_parallel, curr_layer=curr_layer, forward_type=forward_type
        )
        if self.reduce_results and self.tp_size > 1:
            output_ = tensor_model_parallel_all_reduce(output_parallel)
        else:
            output_ = output_parallel

        hct = HeteroControl()
        wgt_buf: HeteroModelLayer = hct.get_curr_wgt_buf(curr_layer)

        if hct.is_gpu_wgt(curr_layer):
            if not self.skip_bias_add:
                output = output_ + self.bias if self.bias is not None else output_
                output_bias = None
            else:
                output = output_
                output_bias = self.bias
            return output, output_bias

        bias = None
        match (forward_type):
            case LinearForwardType.PROJ:
                if (wgt_buf.b_o is not None) and (self.bias is not None):
                    bias = wgt_buf.b_o.tensor

            case LinearForwardType.GATE_UP:
                if (wgt_buf.b_gate_up is not None) and (self.bias is not None):
                    bias = wgt_buf.b_gate_up.tensor

            case LinearForwardType.DOWN:
                if (wgt_buf.b_down is not None) and (self.bias is not None):
                    bias = wgt_buf.b_down.tensor

        if not self.skip_bias_add:
            output = output_ + bias if bias is not None else output_
            output_bias = None
        else:
            output = output_
            output_bias = bias
        return output, output_bias

    def extra_repr(self) -> str:
        s = f"input_features={self.input_size_per_partition}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        s += f", tp_size={self.tp_size}"
        s += f", reduce_results={self.reduce_results}"
        return s
