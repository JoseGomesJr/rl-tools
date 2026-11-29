#include "../../../version.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_NN_LAYERS_DENSE_OPERATIONS_W8A32_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_NN_LAYERS_DENSE_OPERATIONS_W8A32_H

#include "../../../nn/layers/dense/operations_generic.h"
#include "../../../nn/parameters/quantized_w8a32.h"
#include "../../../devices/arm.h"

/*
 W8A32 dense forward: y[r] = act(scale[r] * sum_c (float)q[r][c] * x[c] + bias[r]).
 Same loop shape as operations_arm/opt.h (4x unrolled, same accumulation order, no intrinsics); the only
 differences are the int8 -> float conversion of each weight and the per-row scale before the bias.
 Include it in place of opt.h. Two overloads (DEVICE& and arm::OPT&) share one body: the pattern on the layer
 type makes them more specialized than the generic evaluate (operations_generic.h) and, for arm::OPT, than opt.h.
*/
RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools{
    namespace nn::layers::dense::w8a32{
        template<typename DEVICE, typename LAYER_SPEC, typename INPUT_SPEC, typename OUTPUT_SPEC>
        void evaluate(const LayerForward<LAYER_SPEC>& layer, const Matrix<INPUT_SPEC>& input, Matrix<OUTPUT_SPEC>& output){
            static_assert(check_input_output<LAYER_SPEC, INPUT_SPEC, OUTPUT_SPEC>);
            static_assert(INPUT_SPEC::COL_PITCH == 1);
            static_assert(OUTPUT_SPEC::COL_PITCH == 1);
            static_assert(decltype(layer.weights.values)::SPEC::STRIDE::template GET<1> == 1);
            static_assert(decltype(layer.weights.scales)::SPEC::STRIDE::template GET<0> == 1); // walked with scale++
            static_assert(decltype(layer.biases.parameters)::SPEC::STRIDE::template GET<0> == 1); // walked with bias++ (as in opt.h)
            using T = typename OUTPUT_SPEC::T;
            using TI = typename LAYER_SPEC::TI;
            constexpr TI ROW_STRIDE = decltype(layer.weights.values)::SPEC::STRIDE::template GET<0>;

            const T* input_row = input._data;
            T* output_row = output._data;
            for(TI batch_i = 0; batch_i < INPUT_SPEC::ROWS; batch_i++){
                const int8_t* weights_row = layer.weights.values._data;
                const T* scale = layer.weights.scales._data;
                const T* bias = layer.biases.parameters._data;
                T* y = output_row;
                for(TI row_i = 0; row_i < LAYER_SPEC::OUTPUT_DIM; row_i++){
                    const int8_t* q = weights_row;
                    const T* x = input_row;
                    T acc = 0;
                    for(TI i = LAYER_SPEC::INPUT_DIM >> 2; i > 0; i--){
                        acc += (T)*q++ * *x++;
                        acc += (T)*q++ * *x++;
                        acc += (T)*q++ * *x++;
                        acc += (T)*q++ * *x++;
                    }
                    for(TI i = LAYER_SPEC::INPUT_DIM % 4; i > 0; i--){
                        acc += (T)*q++ * *x++;
                    }
                    acc = acc * *scale++ + *bias++;
                    *y++ = activation<typename DEVICE::SPEC::MATH, T, LAYER_SPEC::ACTIVATION_FUNCTION>(acc);
                    weights_row += ROW_STRIDE;
                }
                output_row += OUTPUT_SPEC::ROW_PITCH;
                input_row += INPUT_SPEC::ROW_PITCH;
            }
        }
    }

    template<typename DEVICE, typename CONFIG, bool DYNAMIC_ALLOCATION, bool CONST, typename INPUT_SHAPE, typename INPUT_SPEC, typename OUTPUT_SPEC, typename RNG, typename MODE = mode::Default<>>
    void evaluate(DEVICE& device, const nn::layers::dense::LayerForward<nn::layers::dense::Specification<CONFIG, nn::capability::Forward<DYNAMIC_ALLOCATION, CONST, nn::parameters::QuantizedW8A32>, INPUT_SHAPE>>& layer, const Matrix<INPUT_SPEC>& input, Matrix<OUTPUT_SPEC>& output, nn::layers::dense::Buffer&, RNG& rng, const Mode<MODE>& mode = Mode<mode::Default<>>{}){
        nn::layers::dense::w8a32::evaluate<DEVICE>(layer, input, output);
    }
    template<typename DEV_SPEC, typename CONFIG, bool DYNAMIC_ALLOCATION, bool CONST, typename INPUT_SHAPE, typename INPUT_SPEC, typename OUTPUT_SPEC, typename RNG, typename MODE = mode::Default<>>
    void evaluate(devices::arm::OPT<DEV_SPEC>& device, const nn::layers::dense::LayerForward<nn::layers::dense::Specification<CONFIG, nn::capability::Forward<DYNAMIC_ALLOCATION, CONST, nn::parameters::QuantizedW8A32>, INPUT_SHAPE>>& layer, const Matrix<INPUT_SPEC>& input, Matrix<OUTPUT_SPEC>& output, nn::layers::dense::Buffer&, RNG& rng, const Mode<MODE>& mode = Mode<mode::Default<>>{}){
        nn::layers::dense::w8a32::evaluate<devices::arm::OPT<DEV_SPEC>>(layer, input, output);
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
