#pragma once

#include <torch/extension.h>

void store_icache(torch::Tensor& input, torch::Tensor& icache, torch::Tensor& mapping_table);

void load_icache(torch::Tensor& icache, torch::Tensor& input, torch::Tensor& mapping_table);

void decompress_activation(torch::Tensor& act_buf,
                           torch::Tensor& act_buf_offset,
                           torch::Tensor& sp_value_pages,
                           torch::Tensor& sp_idx_pages,
                           torch::Tensor& row_ptrs,
                           torch::Tensor& sp_offset);
