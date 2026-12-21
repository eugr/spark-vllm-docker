// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
void exl3x_rot_in_cuda(const at::Tensor&, int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                       at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t);
void exl3x_gateup_epilogue_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                double, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("rot_in", &exl3x_rot_in_cuda); m.def("gateup_epilogue", &exl3x_gateup_epilogue_cuda); }
