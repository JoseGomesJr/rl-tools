#include "../../version.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_NN_PARAMETERS_QUANTIZED_W8A32_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_NN_PARAMETERS_QUANTIZED_W8A32_H

#include <stdint.h>
#include "../../containers/tensor/tensor.h"
#include "../../utils/generic/typing.h"
#include "parameters.h"

/*
 W8A32: int8 weights with one float scale per output row (W[r][c] ~= scales[r] * values[r][c]).
 Biases and activations stay float. Selected through nn::capability::Forward<DYN, CONST, QuantizedW8A32>.
 Forward only: no gradients, no init, no persistence (checkpoints are emitted by quantizacao/ptq/w8a32.py).
*/
RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::nn::parameters{
    struct QuantizedW8A32{
        // Same type as Plain::Specification (alias), so the emitted PARAMETER_SPEC stays valid
        template <typename T_TYPE_POLICY, typename T_TI, typename T_SHAPE, typename T_GROUP_TAG, typename T_CATEGORY_TAG, bool T_DYNAMIC_ALLOCATION, bool T_CONST=false>
        using Specification = Plain::Specification<T_TYPE_POLICY, T_TI, T_SHAPE, T_GROUP_TAG, T_CATEGORY_TAG, T_DYNAMIC_ALLOCATION, T_CONST>;

        template <typename T_SPEC>
        struct WeightsInstance{
            using SPEC = T_SPEC;
            using TI = typename SPEC::TI;
            using T_PARAMETER = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Parameter>;
            using VALUES_SHAPE = typename SPEC::SHAPE; // [OUTPUT_DIM, INPUT_DIM]
            using SCALES_SHAPE = tensor::Shape<TI, VALUES_SHAPE::template GET<0>>; // [OUTPUT_DIM]
            Tensor<tensor::Specification<int8_t, TI, VALUES_SHAPE, SPEC::DYNAMIC_ALLOCATION, tensor::RowMajorStride<VALUES_SHAPE>, SPEC::CONST>> values;
            Tensor<tensor::Specification<T_PARAMETER, TI, SCALES_SHAPE, SPEC::DYNAMIC_ALLOCATION, tensor::RowMajorStride<SCALES_SHAPE>, SPEC::CONST>> scales;
        };

        // Biases keep the Plain (float) instance; weights get values + scales
        template <typename T_SPEC>
        using Instance = utils::typing::conditional_t<utils::typing::is_same_v<typename T_SPEC::CATEGORY_TAG, categories::Biases>, Plain::Instance<T_SPEC>, WeightsInstance<T_SPEC>>;
    };
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
