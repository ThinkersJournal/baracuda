// SPDX-License-Identifier: MIT OR Apache-2.0
// baracuda-tensorrt-sys — C-ABI shim over the TensorRT 10 C++ runtime API.
//
// TensorRT ships no flat C ABI: its public API is C++ only, and `libnvinfer`
// exports just `getInferLibVersion` + `createInferRuntime_INTERNAL` as
// `extern "C"`. This translation unit supplies the flat `trt*` symbols the
// baracuda Rust side calls, each forwarding to a TensorRT C++ method.
//
// Link discipline — this object references NO libnvinfer symbol:
//   * It never calls the factory; the Rust side resolves
//     `createInferRuntime_INTERNAL` via libloading and hands the resulting
//     `IRuntime*` (as an opaque `void*`) into the functions below.
//   * Every operation is a *virtual* call dispatched through the object's
//     vtable (the inline public wrappers in NvInferRuntime.h forward to
//     `mImpl->...`). A vtable call needs only the class layout from the
//     headers — no link-time symbol. The vtable itself lives inside the
//     libnvinfer module that the Rust loader has already mapped into the
//     process, so the calls land in libnvinfer's code at runtime.
//   * Teardown uses `delete`, which dispatches the public `virtual ~X()` and
//     frees with TensorRT's own allocator (the deleting-destructor in the
//     vtable). Only the C++ runtime's `operator delete` is referenced, which
//     the `cc`/host C++ toolchain links automatically.
//
// Consequence: building this shim needs the TensorRT SDK *headers* (and the
// CUDA headers they include for `cudaStream_t`), but no import library, and no
// TensorRT at all when the `shim` feature is off.
//
// Signatures verified against TensorRT 10.7 headers (NvInferRuntime.h,
// NvInferRuntimeBase.h) — see crates/baracuda-tensorrt/AUDIT.md.

#include "NvInfer.h"
#include "NvOnnxParser.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

using namespace nvinfer1;

namespace {

// An `IOutputAllocator` over one caller-owned buffer: it never allocates, it
// refuses a request larger than the buffer, and it records the output's shape.
class BoundedOutput final : public IOutputAllocator {
public:
    BoundedOutput(void* buffer, std::uint64_t capacity) noexcept
        : buffer_(buffer), capacity_(capacity) {}

#if NV_TENSORRT_VERSION >= 100000
    void* reallocateOutputAsync(const char*, void*, std::uint64_t size, std::uint64_t,
                                cudaStream_t) noexcept override {
        return size <= capacity_ ? buffer_ : nullptr;
    }
#else
    void* reallocateOutput(const char*, void*, std::uint64_t size, std::uint64_t) noexcept override {
        return size <= capacity_ ? buffer_ : nullptr;
    }
#endif

    void notifyShape(const char*, const Dims& shape) noexcept override {
        dims = shape;
        reported = true;
    }

    Dims dims{};
    bool reported = false;

private:
    void* buffer_;
    std::uint64_t capacity_;
};


// An `ILogger` that forwards every message to a Rust callback. TensorRT keeps
// one logger per process and may keep the `ILogger*` it was first handed for as
// long as any builder or runtime lives, so the Rust side creates exactly one of
// these and never destroys it.
class CallbackLogger final : public ILogger {
public:
    using Callback = void (*)(std::int32_t severity, const char* msg, void* user);

    CallbackLogger(Callback cb, void* user) noexcept : cb_(cb), user_(user) {}

    void log(Severity severity, const char* msg) noexcept override {
        cb_(static_cast<std::int32_t>(severity), msg, user_);
    }

private:
    Callback cb_;
    void* user_;
};

// An INT8 calibrator whose four callbacks are Rust functions. `Base` picks the algorithm
// (entropy-2 or min-max); TensorRT reads `getAlgorithm()` from it.
struct CalibratorCallbacks {
    std::int32_t (*batch_size)(void* user);
    // Fills `bindings[0..n)` with device pointers for `names[0..n)`; false ends calibration.
    bool (*get_batch)(void* user, void* bindings[], const char* names[], std::int32_t n);
    // The cached table, or null (length 0) when there is none.
    const void* (*read_cache)(void* user, std::size_t* length);
    void (*write_cache)(void* user, const void* data, std::size_t length);
};

template <class Base>
class RustCalibrator final : public Base {
public:
    RustCalibrator(CalibratorCallbacks cb, void* user) noexcept : cb_(cb), user_(user) {}

    std::int32_t getBatchSize() const noexcept override { return cb_.batch_size(user_); }
    bool getBatch(void* bindings[], const char* names[], std::int32_t n) noexcept override {
        return cb_.get_batch(user_, bindings, names, n);
    }
    const void* readCalibrationCache(std::size_t& length) noexcept override {
        return cb_.read_cache(user_, &length);
    }
    void writeCalibrationCache(const void* data, std::size_t length) noexcept override {
        cb_.write_cache(user_, data, length);
    }

private:
    CalibratorCallbacks cb_;
    void* user_;
};

}  // namespace

// Handles cross the boundary as opaque `void*`; `cudaStream_t` is itself a
// pointer, so it crosses as `void*` too. All structs returned/taken by value
// (`Dims`) use the platform C struct ABI, which matches the Rust `#[repr(C)]`
// `trtDims_t` (same `{ int32_t nbDims; int64_t d[8]; }` layout).

extern "C" {

// ---- ILogger ------------------------------------------------------------

// Returns an `ILogger*` (upcast before it becomes `void*`, so the pointer
// `createInferRuntime_INTERNAL` receives is a real `ILogger*`).
void* trtLoggerCreate(CallbackLogger::Callback cb, void* user) noexcept {
    return static_cast<ILogger*>(new (std::nothrow) CallbackLogger(cb, user));
}

void trtLoggerDestroy(void* logger) noexcept {
    delete static_cast<ILogger*>(logger);
}

// ---- IRuntime -----------------------------------------------------------

ICudaEngine* trtRuntimeDeserializeCudaEngine(
    void* runtime, const void* blob, std::size_t size) noexcept {
    return static_cast<IRuntime*>(runtime)->deserializeCudaEngine(blob, size);
}

void trtRuntimeDestroy(void* runtime) noexcept {
    delete static_cast<IRuntime*>(runtime);
}

// ---- ICudaEngine --------------------------------------------------------

void trtCudaEngineDestroy(void* engine) noexcept {
    delete static_cast<ICudaEngine*>(engine);
}

std::int32_t trtCudaEngineGetNbIOTensors(void* engine) noexcept {
    return static_cast<ICudaEngine*>(engine)->getNbIOTensors();
}

const char* trtCudaEngineGetIOTensorName(void* engine, std::int32_t index) noexcept {
    return static_cast<ICudaEngine*>(engine)->getIOTensorName(index);
}

TensorIOMode trtCudaEngineGetTensorIOMode(void* engine, const char* name) noexcept {
    return static_cast<ICudaEngine*>(engine)->getTensorIOMode(name);
}

DataType trtCudaEngineGetTensorDataType(void* engine, const char* name) noexcept {
    return static_cast<ICudaEngine*>(engine)->getTensorDataType(name);
}

Dims trtCudaEngineGetTensorShape(void* engine, const char* name) noexcept {
    return static_cast<ICudaEngine*>(engine)->getTensorShape(name);
}

std::int32_t trtCudaEngineGetTensorBytesPerComponent(void* engine, const char* name) noexcept {
    return static_cast<ICudaEngine*>(engine)->getTensorBytesPerComponent(name);
}

IExecutionContext* trtCudaEngineCreateExecutionContext(void* engine) noexcept {
    return static_cast<ICudaEngine*>(engine)->createExecutionContext();
}

IExecutionContext* trtCudaEngineCreateExecutionContextWithStrategy(
    void* engine, std::int32_t strategy) noexcept {
    return static_cast<ICudaEngine*>(engine)->createExecutionContext(
        static_cast<ExecutionContextAllocationStrategy>(strategy));
}

const char* trtCudaEngineGetName(void* engine) noexcept {
    return static_cast<ICudaEngine*>(engine)->getName();
}

std::int32_t trtCudaEngineGetNbOptimizationProfiles(void* engine) noexcept {
    return static_cast<ICudaEngine*>(engine)->getNbOptimizationProfiles();
}

IHostMemory* trtCudaEngineSerialize(void* engine) noexcept {
    return static_cast<ICudaEngine*>(engine)->serialize();
}

// ---- IExecutionContext --------------------------------------------------

void trtExecutionContextDestroy(void* context) noexcept {
    delete static_cast<IExecutionContext*>(context);
}

bool trtExecutionContextSetInputShape(void* context, const char* name, const Dims* dims) noexcept {
    return static_cast<IExecutionContext*>(context)->setInputShape(name, *dims);
}

Dims trtExecutionContextGetTensorShape(void* context, const char* name) noexcept {
    return static_cast<IExecutionContext*>(context)->getTensorShape(name);
}

bool trtExecutionContextSetTensorAddress(void* context, const char* name, void* data) noexcept {
    return static_cast<IExecutionContext*>(context)->setTensorAddress(name, data);
}

void* trtExecutionContextGetTensorAddress(void* context, const char* name) noexcept {
    // Public method returns `void const*`; baracuda surfaces a mutable pointer
    // (it is the device address the caller themselves bound).
    return const_cast<void*>(static_cast<IExecutionContext*>(context)->getTensorAddress(name));
}

bool trtExecutionContextEnqueueV3(void* context, void* stream) noexcept {
    return static_cast<IExecutionContext*>(context)->enqueueV3(
        reinterpret_cast<cudaStream_t>(stream));
}

// ---- bounded outputs ----------------------------------------------------

void* trtBoundedOutputCreate(void* buffer, std::uint64_t capacity) noexcept {
    return new (std::nothrow) BoundedOutput(buffer, capacity);
}

void trtBoundedOutputDestroy(void* output) noexcept {
    delete static_cast<BoundedOutput*>(output);
}

void trtBoundedOutputReset(void* output) noexcept {
    static_cast<BoundedOutput*>(output)->reported = false;
}

bool trtBoundedOutputShape(void* output, Dims* dims) noexcept {
    auto* bounded = static_cast<BoundedOutput*>(output);
    if (bounded->reported) {
        *dims = bounded->dims;
    }
    return bounded->reported;
}

bool trtExecutionContextSetOutputAllocator(void* context, const char* name, void* output) noexcept {
    return static_cast<IExecutionContext*>(context)->setOutputAllocator(
        name, static_cast<BoundedOutput*>(output));
}

// ---- IHostMemory --------------------------------------------------------

void* trtHostMemoryData(void* mem) noexcept {
    return static_cast<IHostMemory*>(mem)->data();
}

std::size_t trtHostMemorySize(void* mem) noexcept {
    return static_cast<IHostMemory*>(mem)->size();
}

void trtHostMemoryDestroy(void* mem) noexcept {
    delete static_cast<IHostMemory*>(mem);
}

}  // extern "C"

// ---- Builder side (IBuilder / IBuilderConfig / INetworkDefinition) -------
//
// Same discipline as the runtime half: every call is a vtable dispatch on a
// pointer the Rust side obtained from libnvinfer's `createInferBuilder_INTERNAL`
// (resolved through libloading), so this object references no libnvinfer
// symbol. Layers cross the boundary as `ILayer*` (never a subclass pointer)
// and are cast back to their concrete type only inside the matching setter.

static inline IBuilder* asBuilder(void* p) noexcept { return static_cast<IBuilder*>(p); }
static inline IBuilderConfig* asConfig(void* p) noexcept { return static_cast<IBuilderConfig*>(p); }
static inline INetworkDefinition* asNetwork(void* p) noexcept { return static_cast<INetworkDefinition*>(p); }
static inline ITensor* asTensor(void* p) noexcept { return static_cast<ITensor*>(p); }
static inline ILayer* asLayer(void* p) noexcept { return static_cast<ILayer*>(p); }
static inline void* Out(ILayer* l) noexcept { return l; }

extern "C" {

// ---- IBuilder -----------------------------------------------------------

void trtBuilderDestroy(void* builder) noexcept { delete asBuilder(builder); }

void* trtBuilderCreateNetwork(void* builder, std::uint32_t flags) noexcept {
    return asBuilder(builder)->createNetworkV2(flags);
}

void* trtBuilderCreateConfig(void* builder) noexcept { return asBuilder(builder)->createBuilderConfig(); }

IHostMemory* trtBuilderBuildSerialized(void* builder, void* network, void* config) noexcept {
    return asBuilder(builder)->buildSerializedNetwork(*asNetwork(network), *asConfig(config));
}

// ---- IBuilderConfig -----------------------------------------------------

void trtConfigDestroy(void* config) noexcept { delete asConfig(config); }

void trtConfigSetMemoryPoolLimit(void* config, std::int32_t pool, std::size_t size) noexcept {
    asConfig(config)->setMemoryPoolLimit(static_cast<MemoryPoolType>(pool), size);
}

std::size_t trtConfigGetMemoryPoolLimit(void* config, std::int32_t pool) noexcept {
    return asConfig(config)->getMemoryPoolLimit(static_cast<MemoryPoolType>(pool));
}

// `feature` is a `PreviewFeature` value.
void trtConfigSetPreviewFeature(void* config, std::int32_t feature, bool on) noexcept {
    asConfig(config)->setPreviewFeature(static_cast<PreviewFeature>(feature), on);
}

void trtConfigSetFlag(void* config, std::int32_t flag, bool on) noexcept {
    if (on) {
        asConfig(config)->setFlag(static_cast<BuilderFlag>(flag));
    } else {
        asConfig(config)->clearFlag(static_cast<BuilderFlag>(flag));
    }
}

bool trtConfigGetFlag(void* config, std::int32_t flag) noexcept {
    return asConfig(config)->getFlag(static_cast<BuilderFlag>(flag));
}

void trtConfigSetOptimizationLevel(void* config, std::int32_t level) noexcept {
    asConfig(config)->setBuilderOptimizationLevel(level);
}

std::int32_t trtConfigGetOptimizationLevel(void* config) noexcept {
    return asConfig(config)->getBuilderOptimizationLevel();
}

// ---- INetworkDefinition -------------------------------------------------

void trtNetworkDestroy(void* network) noexcept { delete asNetwork(network); }

void* trtNetworkAddInput(void* network, const char* name, std::int32_t type, const Dims* dims) noexcept {
    return asNetwork(network)->addInput(name, static_cast<DataType>(type), *dims);
}

void trtNetworkMarkOutput(void* network, void* tensor) noexcept { asNetwork(network)->markOutput(*asTensor(tensor)); }

std::int32_t trtNetworkGetNbInputs(void* network) noexcept { return asNetwork(network)->getNbInputs(); }
std::int32_t trtNetworkGetNbOutputs(void* network) noexcept { return asNetwork(network)->getNbOutputs(); }
std::int32_t trtNetworkGetNbLayers(void* network) noexcept { return asNetwork(network)->getNbLayers(); }

void* trtNetworkAddElementWise(void* network, void* a, void* b, std::int32_t op) noexcept {
    return Out(asNetwork(network)->addElementWise(*asTensor(a), *asTensor(b), static_cast<ElementWiseOperation>(op)));
}

void* trtNetworkAddActivation(void* network, void* in, std::int32_t type) noexcept {
    return Out(asNetwork(network)->addActivation(*asTensor(in), static_cast<ActivationType>(type)));
}

void* trtNetworkAddUnary(void* network, void* in, std::int32_t op) noexcept {
    return Out(asNetwork(network)->addUnary(*asTensor(in), static_cast<UnaryOperation>(op)));
}

void* trtNetworkAddMatrixMultiply(
    void* network, void* a, std::int32_t op_a, void* b, std::int32_t op_b) noexcept {
    return Out(asNetwork(network)->addMatrixMultiply(
        *asTensor(a), static_cast<MatrixOperation>(op_a), *asTensor(b), static_cast<MatrixOperation>(op_b)));
}

void* trtNetworkAddConstant(void* network, const Dims* dims, std::int32_t type, const void* values,
                            std::int64_t count) noexcept {
    Weights w{static_cast<DataType>(type), values, count};
    return Out(asNetwork(network)->addConstant(*dims, w));
}

void* trtNetworkAddShuffle(void* network, void* in) noexcept {
    return Out(asNetwork(network)->addShuffle(*asTensor(in)));
}

void* trtNetworkAddReduce(void* network, void* in, std::int32_t op, std::uint32_t axes,
                          bool keep_dims) noexcept {
    return Out(asNetwork(network)->addReduce(*asTensor(in), static_cast<ReduceOperation>(op), axes, keep_dims));
}

void* trtNetworkAddSoftMax(void* network, void* in) noexcept {
    return Out(asNetwork(network)->addSoftMax(*asTensor(in)));
}

void* trtNetworkAddConcatenation(void* network, void* const* inputs, std::int32_t n) noexcept {
    // `ITensor* const*` and `void* const*` have the same representation; copy
    // into a typed array rather than rely on that.
    ITensor* tensors[64];
    if (n < 0 || n > 64) {
        return nullptr;
    }
    for (std::int32_t i = 0; i < n; ++i) {
        tensors[i] = asTensor(inputs[i]);
    }
    return Out(asNetwork(network)->addConcatenation(tensors, n));
}

void* trtNetworkAddCast(void* network, void* in, std::int32_t type) noexcept {
    return Out(asNetwork(network)->addCast(*asTensor(in), static_cast<DataType>(type)));
}

void* trtNetworkAddIdentity(void* network, void* in) noexcept {
    return Out(asNetwork(network)->addIdentity(*asTensor(in)));
}

void* trtNetworkAddConvolutionNd(void* network, void* in, std::int64_t nbOutputMaps,
                                 const Dims* kernelSize, const void* kernel, std::int64_t kernelCount,
                                 const void* bias, std::int64_t biasCount) noexcept {
    Weights k{DataType::kFLOAT, kernel, kernelCount};
    Weights b{DataType::kFLOAT, bias, biasCount};
    return Out(asNetwork(network)->addConvolutionNd(*asTensor(in), nbOutputMaps, *kernelSize, k, b));
}

void* trtNetworkAddPoolingNd(void* network, void* in, std::int32_t type, const Dims* windowSize) noexcept {
    return Out(asNetwork(network)->addPoolingNd(*asTensor(in), static_cast<PoolingType>(type), *windowSize));
}

void* trtNetworkAddDeconvolutionNd(void* network, void* in, std::int64_t nbOutputMaps,
                                   const Dims* kernelSize, const void* kernel, std::int64_t kernelCount,
                                   const void* bias, std::int64_t biasCount) noexcept {
    Weights k{DataType::kFLOAT, kernel, kernelCount};
    Weights b{DataType::kFLOAT, bias, biasCount};
    return Out(asNetwork(network)->addDeconvolutionNd(*asTensor(in), nbOutputMaps, *kernelSize, k, b));
}

void* trtNetworkAddSlice(void* network, void* in, const Dims* start, const Dims* size,
                         const Dims* stride) noexcept {
    return Out(asNetwork(network)->addSlice(*asTensor(in), *start, *size, *stride));
}

void* trtNetworkAddGather(void* network, void* data, void* indices, std::int32_t axis) noexcept {
    return Out(asNetwork(network)->addGather(*asTensor(data), *asTensor(indices), axis));
}

void* trtNetworkAddSelect(void* network, void* cond, void* then_in, void* else_in) noexcept {
    return Out(asNetwork(network)->addSelect(*asTensor(cond), *asTensor(then_in), *asTensor(else_in)));
}

void* trtNetworkAddTopK(void* network, void* in, std::int32_t op, std::int32_t k,
                        std::uint32_t axes) noexcept {
#if NV_TENSORRT_VERSION >= 101400
    return Out(asNetwork(network)->addTopK(*asTensor(in), static_cast<TopKOperation>(op), k, axes,
                                           DataType::kINT32));
#else
    return Out(asNetwork(network)->addTopK(*asTensor(in), static_cast<TopKOperation>(op), k, axes));
#endif
}

void* trtNetworkAddCumulative(void* network, void* in, void* axis, std::int32_t op, bool exclusive,
                              bool reverse) noexcept {
    return Out(asNetwork(network)->addCumulative(
        *asTensor(in), *asTensor(axis), static_cast<CumulativeOperation>(op), exclusive, reverse));
}

void* trtNetworkAddScatter(void* network, void* data, void* indices, void* updates,
                           std::int32_t mode) noexcept {
    return Out(asNetwork(network)->addScatter(*asTensor(data), *asTensor(indices),
                                              *asTensor(updates), static_cast<ScatterMode>(mode)));
}

void* trtNetworkAddNormalization(void* network, void* in, void* scale, void* bias,
                                 std::uint32_t axes, float epsilon) noexcept {
#if NV_TENSORRT_VERSION >= 101500
    auto* layer = asNetwork(network)->addNormalizationV2(*asTensor(in), *asTensor(scale),
                                                         *asTensor(bias), axes);
#else
    auto* layer = asNetwork(network)->addNormalization(*asTensor(in), *asTensor(scale),
                                                       *asTensor(bias), axes);
#endif
    if (layer != nullptr) {
        layer->setEpsilon(epsilon);
    }
    return Out(layer);
}

void* trtNetworkAddOneHot(void* network, void* indices, void* values, void* depth,
                          std::int32_t axis) noexcept {
    return Out(asNetwork(network)->addOneHot(*asTensor(indices), *asTensor(values),
                                             *asTensor(depth), axis));
}

void* trtNetworkAddReverseSequence(void* network, void* in, void* lens, std::int32_t batchAxis,
                                   std::int32_t sequenceAxis) noexcept {
    auto* layer = asNetwork(network)->addReverseSequence(*asTensor(in), *asTensor(lens));
    if (layer != nullptr) {
        layer->setBatchAxis(batchAxis);
        layer->setSequenceAxis(sequenceAxis);
    }
    return Out(layer);
}

void* trtNetworkAddGridSample(void* network, void* in, void* grid, std::int32_t interpolation,
                              bool alignCorners, std::int32_t sampleMode) noexcept {
    auto* layer = asNetwork(network)->addGridSample(*asTensor(in), *asTensor(grid));
    if (layer != nullptr) {
        layer->setInterpolationMode(static_cast<InterpolationMode>(interpolation));
        layer->setAlignCorners(alignCorners);
        if (!layer->setSampleMode(static_cast<SampleMode>(sampleMode))) {
            return nullptr;
        }
    }
    return Out(layer);
}

void* trtNetworkAddNonZero(void* network, void* in) noexcept {
#if NV_TENSORRT_VERSION >= 101400
    return Out(asNetwork(network)->addNonZero(*asTensor(in), DataType::kINT32));
#else
    return Out(asNetwork(network)->addNonZero(*asTensor(in)));
#endif
}

void* trtNetworkAddNms(void* network, void* boxes, void* scores, void* maxPerClass, void* iou,
                       void* score, std::int32_t format) noexcept {
#if NV_TENSORRT_VERSION >= 101400
    auto* layer = asNetwork(network)->addNMS(*asTensor(boxes), *asTensor(scores),
                                             *asTensor(maxPerClass), DataType::kINT32);
#else
    auto* layer = asNetwork(network)->addNMS(*asTensor(boxes), *asTensor(scores),
                                             *asTensor(maxPerClass));
#endif
    if (layer != nullptr) {
        layer->setInput(3, *asTensor(iou));
        layer->setInput(4, *asTensor(score));
        layer->setBoundingBoxFormat(static_cast<BoundingBoxFormat>(format));
    }
    return Out(layer);
}

void* trtNetworkAddResize(void* network, void* in) noexcept {
    return Out(asNetwork(network)->addResize(*asTensor(in)));
}

// ---- ILayer / ITensor ---------------------------------------------------

void* trtLayerGetOutput(void* layer, std::int32_t index) noexcept { return asLayer(layer)->getOutput(index); }
std::int32_t trtLayerGetNbOutputs(void* layer) noexcept { return asLayer(layer)->getNbOutputs(); }
void trtLayerSetName(void* layer, const char* name) noexcept { asLayer(layer)->setName(name); }
std::int32_t trtLayerGetType(void* layer) noexcept { return static_cast<std::int32_t>(asLayer(layer)->getType()); }

void trtTensorSetName(void* tensor, const char* name) noexcept { asTensor(tensor)->setName(name); }
const char* trtTensorGetName(void* tensor) noexcept { return asTensor(tensor)->getName(); }
Dims trtTensorGetDimensions(void* tensor) noexcept { return asTensor(tensor)->getDimensions(); }
std::int32_t trtTensorGetType(void* tensor) noexcept {
    return static_cast<std::int32_t>(asTensor(tensor)->getType());
}

// ---- layer-specific setters --------------------------------------------

void trtActivationSetAlpha(void* layer, float alpha) noexcept {
    static_cast<IActivationLayer*>(asLayer(layer))->setAlpha(alpha);
}

void trtActivationSetBeta(void* layer, float beta) noexcept {
    static_cast<IActivationLayer*>(asLayer(layer))->setBeta(beta);
}

void trtShuffleSetReshapeDims(void* layer, const Dims* dims) noexcept {
    static_cast<IShuffleLayer*>(asLayer(layer))->setReshapeDimensions(*dims);
}

void trtShuffleSetFirstTranspose(void* layer, const std::int32_t* order) noexcept {
    Permutation p{};
    for (int i = 0; i < Dims::MAX_DIMS; ++i) {
        p.order[i] = order[i];
    }
    static_cast<IShuffleLayer*>(asLayer(layer))->setFirstTranspose(p);
}

void trtShuffleSetSecondTranspose(void* layer, const std::int32_t* order) noexcept {
    Permutation p{};
    for (int i = 0; i < Dims::MAX_DIMS; ++i) {
        p.order[i] = order[i];
    }
    static_cast<IShuffleLayer*>(asLayer(layer))->setSecondTranspose(p);
}

// ---- network inputs / outputs by index ----------------------------------

void* trtNetworkGetInput(void* network, std::int32_t index) noexcept {
    return asNetwork(network)->getInput(index);
}

void* trtNetworkGetOutput(void* network, std::int32_t index) noexcept {
    return asNetwork(network)->getOutput(index);
}

// ---- ONNX parser (nvonnxparser::IParser) --------------------------------
//
// Created from Rust through `createNvOnnxParser_INTERNAL` in
// nvonnxparser_10.dll / libnvonnxparser.so.10; every call here is a vtable
// dispatch, so this object references no parser symbol either.

static inline nvonnxparser::IParser* asParser(void* p) noexcept {
    return static_cast<nvonnxparser::IParser*>(p);
}

void trtOnnxParserDestroy(void* parser) noexcept { delete asParser(parser); }

bool trtOnnxParserParse(void* parser, const void* data, std::size_t size, const char* path) noexcept {
    return asParser(parser)->parse(data, size, path);
}

std::int32_t trtOnnxParserGetNbErrors(void* parser) noexcept { return asParser(parser)->getNbErrors(); }
void trtOnnxParserClearErrors(void* parser) noexcept { asParser(parser)->clearErrors(); }

bool trtOnnxParserSupportsOperator(void* parser, const char* op) noexcept {
    return asParser(parser)->supportsOperator(op);
}

// Error `index` fields. Strings are owned by the parser and valid until the
// next parse or clearErrors.
std::int32_t trtOnnxParserErrorCode(void* parser, std::int32_t index) noexcept {
    return static_cast<std::int32_t>(asParser(parser)->getError(index)->code());
}
const char* trtOnnxParserErrorDesc(void* parser, std::int32_t index) noexcept {
    return asParser(parser)->getError(index)->desc();
}
std::int32_t trtOnnxParserErrorNode(void* parser, std::int32_t index) noexcept {
    return asParser(parser)->getError(index)->node();
}
const char* trtOnnxParserErrorNodeName(void* parser, std::int32_t index) noexcept {
    return asParser(parser)->getError(index)->nodeName();
}
const char* trtOnnxParserErrorNodeOperator(void* parser, std::int32_t index) noexcept {
    return asParser(parser)->getError(index)->nodeOperator();
}

// ---- optimization profiles ----------------------------------------------

// The profile is owned by the builder that created it: never delete it.
void* trtBuilderCreateOptimizationProfile(void* builder) noexcept {
    return asBuilder(builder)->createOptimizationProfile();
}

bool trtProfileSetDimensions(void* profile, const char* name, std::int32_t selector,
                             const Dims* dims) noexcept {
    return static_cast<IOptimizationProfile*>(profile)->setDimensions(
        name, static_cast<OptProfileSelector>(selector), *dims);
}

Dims trtProfileGetDimensions(void* profile, const char* name, std::int32_t selector) noexcept {
    return static_cast<IOptimizationProfile*>(profile)->getDimensions(
        name, static_cast<OptProfileSelector>(selector));
}

bool trtProfileIsValid(void* profile) noexcept {
    return static_cast<IOptimizationProfile*>(profile)->isValid();
}

std::int32_t trtConfigAddOptimizationProfile(void* config, void* profile) noexcept {
    return asConfig(config)->addOptimizationProfile(static_cast<IOptimizationProfile*>(profile));
}

std::int32_t trtConfigGetNbOptimizationProfiles(void* config) noexcept {
    return asConfig(config)->getNbOptimizationProfiles();
}

Dims trtCudaEngineGetProfileShape(void* engine, const char* name, std::int32_t profile,
                                  std::int32_t selector) noexcept {
    return static_cast<ICudaEngine*>(engine)->getProfileShape(
        name, profile, static_cast<OptProfileSelector>(selector));
}

bool trtExecutionContextSetOptimizationProfileAsync(void* context, std::int32_t profile,
                                                    void* stream) noexcept {
    return static_cast<IExecutionContext*>(context)->setOptimizationProfileAsync(
        profile, reinterpret_cast<cudaStream_t>(stream));
}

std::int32_t trtExecutionContextGetOptimizationProfile(void* context) noexcept {
    return static_cast<IExecutionContext*>(context)->getOptimizationProfile();
}

void trtConcatenationSetAxis(void* layer, std::int32_t axis) noexcept {
    static_cast<IConcatenationLayer*>(asLayer(layer))->setAxis(axis);
}

void trtSoftMaxSetAxes(void* layer, std::uint32_t axes) noexcept {
    static_cast<ISoftMaxLayer*>(asLayer(layer))->setAxes(axes);
}

void trtConvolutionSetStrideNd(void* layer, const Dims* d) noexcept {
    static_cast<IConvolutionLayer*>(asLayer(layer))->setStrideNd(*d);
}
void trtConvolutionSetPaddingNd(void* layer, const Dims* d) noexcept {
    static_cast<IConvolutionLayer*>(asLayer(layer))->setPaddingNd(*d);
}
void trtConvolutionSetDilationNd(void* layer, const Dims* d) noexcept {
    static_cast<IConvolutionLayer*>(asLayer(layer))->setDilationNd(*d);
}
void trtConvolutionSetNbGroups(void* layer, std::int64_t n) noexcept {
    static_cast<IConvolutionLayer*>(asLayer(layer))->setNbGroups(n);
}
void trtResizeSetOutputDimensions(void* layer, const Dims* d) noexcept {
    static_cast<IResizeLayer*>(asLayer(layer))->setOutputDimensions(*d);
}
void trtResizeSetMode(void* layer, std::int32_t mode) noexcept {
    static_cast<IResizeLayer*>(asLayer(layer))->setResizeMode(static_cast<InterpolationMode>(mode));
}
void trtPoolingSetStrideNd(void* layer, const Dims* d) noexcept {
    static_cast<IPoolingLayer*>(asLayer(layer))->setStrideNd(*d);
}
void trtPoolingSetPaddingNd(void* layer, const Dims* d) noexcept {
    static_cast<IPoolingLayer*>(asLayer(layer))->setPaddingNd(*d);
}

void trtDeconvolutionSetStrideNd(void* layer, const Dims* d) noexcept {
    static_cast<IDeconvolutionLayer*>(asLayer(layer))->setStrideNd(*d);
}
void trtDeconvolutionSetPaddingNd(void* layer, const Dims* d) noexcept {
    static_cast<IDeconvolutionLayer*>(asLayer(layer))->setPaddingNd(*d);
}
void trtDeconvolutionSetDilationNd(void* layer, const Dims* d) noexcept {
    static_cast<IDeconvolutionLayer*>(asLayer(layer))->setDilationNd(*d);
}
void trtDeconvolutionSetNbGroups(void* layer, std::int64_t n) noexcept {
    static_cast<IDeconvolutionLayer*>(asLayer(layer))->setNbGroups(n);
}

}  // extern "C"

// ---- plugin registry (nvinfer1::IPluginRegistry) -------------------------
//
// The registry is a process-wide singleton reached through libnvinfer's exported
// `getPluginRegistry`, which the Rust loader resolves; every call here is a
// vtable dispatch. Creators come back as `IPluginCreatorInterface*`; the concrete
// creator type is read from `getInterfaceInfo()` (no RTTI crosses the boundary).

namespace {

enum PluginCreatorKind : std::int32_t { kUnknown = 0, kV1 = 1, kV3One = 2 };

PluginCreatorKind creator_kind(void* creator) noexcept {
    const char* kind = static_cast<IPluginCreatorInterface*>(creator)->getInterfaceInfo().kind;
    if (kind == nullptr) {
        return kUnknown;
    }
    if (std::strcmp(kind, "PLUGIN CREATOR_V1") == 0) {
        return kV1;
    }
    if (std::strcmp(kind, "PLUGIN CREATOR_V3ONE") == 0) {
        return kV3One;
    }
    return kUnknown;
}

}  // namespace

extern "C" {

std::int32_t trtPluginCreatorKind(void* creator) noexcept { return creator_kind(creator); }

// The three accessors below return null for a creator kind this shim cannot read.
const char* trtPluginCreatorName(void* creator) noexcept {
    switch (creator_kind(creator)) {
        case kV1: return static_cast<IPluginCreator*>(creator)->getPluginName();
        case kV3One: return static_cast<IPluginCreatorV3One*>(creator)->getPluginName();
        default: return nullptr;
    }
}

const char* trtPluginCreatorVersion(void* creator) noexcept {
    switch (creator_kind(creator)) {
        case kV1: return static_cast<IPluginCreator*>(creator)->getPluginVersion();
        case kV3One: return static_cast<IPluginCreatorV3One*>(creator)->getPluginVersion();
        default: return nullptr;
    }
}

const char* trtPluginCreatorNamespace(void* creator) noexcept {
    switch (creator_kind(creator)) {
        case kV1: return static_cast<IPluginCreator*>(creator)->getPluginNamespace();
        case kV3One: return static_cast<IPluginCreatorV3One*>(creator)->getPluginNamespace();
        default: return nullptr;
    }
}

// ---- plugins written in Rust ---------------------------------------------

} // extern "C"

namespace {

struct PluginTensor {
    void* data;
    Dims dims;
    std::int32_t dtype;
};

struct RustPluginVTable {
    const void* (*create)(const void*, const std::uint8_t*, std::int32_t);
    void (*retain)(const void*);
    void (*release)(const void*);
    std::int32_t (*outputCount)(const void*);
    // Ranks of the inputs, lengths of the shape inputs, the output; fills `source`: an input
    // index, -1 for a constant, or -(2 + k) for a value of shape input k.
    std::int32_t (*outputShape)(const void*, const std::int32_t*, std::int32_t,
                                const std::int32_t*, std::int32_t, std::int32_t, std::int32_t*,
                                std::int64_t*);
    const std::uint8_t* (*state)(const void*, std::int32_t*);
    bool (*enqueue)(const void*, const PluginTensor*, std::int32_t, const PluginTensor*,
                    std::int32_t, void*, void*);
    // Bytes of scratch memory one run needs, or a negative number to fail the build.
    std::int64_t (*workspaceSize)(const void*, const PluginTensor*, std::int32_t,
                                  const PluginTensor*, std::int32_t);
    // The data type (a `DataType` value) of output `o`, or negative to reject the inputs.
    std::int32_t (*outputType)(const void*, std::int32_t, const std::int32_t*, std::int32_t);
    // Whether the types of positions 0..n (inputs then outputs) can go together.
    bool (*supportsTypes)(const void*, const std::int32_t*, std::int32_t);
    // The input that output `o` shares memory with, or -1.
    std::int32_t (*aliasedInput)(const void*, std::int32_t);
};

// An `IPluginV3` whose behavior is a Rust object, shared by reference count
// between this object and its clones.
class RustPlugin final : public IPluginV3 {
public:
    // Takes over one reference to `instance`.
    RustPlugin(std::string name, std::string version, const void* instance,
               const RustPluginVTable* vtable)
        : name_(std::move(name)), version_(std::move(version)), instance_(instance),
          vtable_(vtable), core_(this), build_(this), runtime_(this) {}

    ~RustPlugin() noexcept override { vtable_->release(instance_); }

    RustPlugin(const RustPlugin&) = delete;
    RustPlugin& operator=(const RustPlugin&) = delete;

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
            case PluginCapabilityType::kCORE: return &core_;
            case PluginCapabilityType::kBUILD: return &build_;
            case PluginCapabilityType::kRUNTIME: return &runtime_;
            default: return nullptr;
        }
    }

    IPluginV3* clone() noexcept override {
        try {
            auto* copy = new RustPlugin(name_, version_, instance_, vtable_);
            vtable_->retain(instance_);
            copy->nbInputs_ = nbInputs_;
            return copy;
        } catch (...) {
            return nullptr;
        }
    }

private:
    struct Core final : IPluginV3OneCore {
        explicit Core(RustPlugin* p) : plugin(p) {}
        AsciiChar const* getPluginName() const noexcept override { return plugin->name_.c_str(); }
        AsciiChar const* getPluginVersion() const noexcept override {
            return plugin->version_.c_str();
        }
        AsciiChar const* getPluginNamespace() const noexcept override { return ""; }
        RustPlugin* plugin;
    };

    struct Build final : IPluginV3OneBuildV2 {
        explicit Build(RustPlugin* p) : plugin(p) {}

        std::int32_t configurePlugin(DynamicPluginTensorDesc const*, std::int32_t nbInputs,
                                     DynamicPluginTensorDesc const*,
                                     std::int32_t) noexcept override {
            plugin->nbInputs_ = nbInputs;
            return 0;
        }

        std::int32_t getOutputDataTypes(DataType* outputTypes, std::int32_t nbOutputs,
                                        const DataType* inputTypes,
                                        std::int32_t nbInputs) const noexcept override {
            try {
                std::vector<std::int32_t> in(nbInputs);
                for (std::int32_t i = 0; i < nbInputs; ++i) {
                    in[i] = static_cast<std::int32_t>(inputTypes[i]);
                }
                for (std::int32_t o = 0; o < nbOutputs; ++o) {
                    std::int32_t type = plugin->vtable_->outputType(plugin->instance_, o,
                                                                    in.data(), nbInputs);
                    if (type < 0) {
                        return 1;
                    }
                    outputTypes[o] = static_cast<DataType>(type);
                }
                return 0;
            } catch (...) {
                return 1;
            }
        }

        std::int32_t getOutputShapes(DimsExprs const* inputs, std::int32_t nbInputs,
                                     DimsExprs const* shapeInputs, std::int32_t nbShapeInputs,
                                     DimsExprs* outputs,
                                     std::int32_t nbOutputs,
                                     IExprBuilder& exprBuilder) noexcept override {
            try {
                std::vector<std::int32_t> ranks(nbInputs);
                for (std::int32_t i = 0; i < nbInputs; ++i) {
                    ranks[i] = inputs[i].nbDims;
                }
                std::vector<std::int32_t> shapeLens(nbShapeInputs);
                for (std::int32_t i = 0; i < nbShapeInputs; ++i) {
                    shapeLens[i] = shapeInputs[i].nbDims;
                }
                for (std::int32_t o = 0; o < nbOutputs; ++o) {
                    std::int32_t source[Dims::MAX_DIMS];
                    std::int64_t value[Dims::MAX_DIMS];
                    std::int32_t rank = plugin->vtable_->outputShape(
                        plugin->instance_, ranks.data(), nbInputs, shapeLens.data(), nbShapeInputs,
                        o, source, value);
                    if (rank < 0) {
                        return 1;
                    }
                    outputs[o].nbDims = rank;
                    for (std::int32_t d = 0; d < rank; ++d) {
                        if (source[d] == -1) {
                            outputs[o].d[d] = exprBuilder.constant(value[d]);
                        } else if (source[d] < -1) {
                            outputs[o].d[d] = shapeInputs[-2 - source[d]].d[value[d]];
                        } else {
                            outputs[o].d[d] = inputs[source[d]].d[value[d]];
                        }
                    }
                }
                return 0;
            } catch (...) {
                return 1;
            }
        }

        bool supportsFormatCombination(std::int32_t pos, DynamicPluginTensorDesc const* inOut,
                                       std::int32_t, std::int32_t) noexcept override {
            if (inOut[pos].desc.format != TensorFormat::kLINEAR) {
                return false;
            }
            try {
                std::vector<std::int32_t> types(pos + 1);
                for (std::int32_t i = 0; i <= pos; ++i) {
                    types[i] = static_cast<std::int32_t>(inOut[i].desc.type);
                }
                return plugin->vtable_->supportsTypes(plugin->instance_, types.data(), pos + 1);
            } catch (...) {
                return false;
            }
        }

        std::int32_t getNbOutputs() const noexcept override {
            return plugin->vtable_->outputCount(plugin->instance_);
        }

        // Only asked when the builder config turns on `kALIASED_PLUGIN_IO_10_03`.
        std::int32_t getAliasedInput(std::int32_t outputIndex) noexcept override {
            return plugin->vtable_->aliasedInput(plugin->instance_, outputIndex);
        }

        // The largest shape each tensor can take, so the scratch buffer fits every run.
        std::size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, std::int32_t nbInputs,
                                     DynamicPluginTensorDesc const* outputs,
                                     std::int32_t nbOutputs) const noexcept override {
            try {
                std::vector<PluginTensor> in(nbInputs);
                for (std::int32_t i = 0; i < nbInputs; ++i) {
                    in[i] = {nullptr, inputs[i].max, static_cast<std::int32_t>(inputs[i].desc.type)};
                }
                std::vector<PluginTensor> out(nbOutputs);
                for (std::int32_t i = 0; i < nbOutputs; ++i) {
                    out[i] = {nullptr, outputs[i].max, static_cast<std::int32_t>(outputs[i].desc.type)};
                }
                std::int64_t bytes = plugin->vtable_->workspaceSize(
                    plugin->instance_, in.data(), nbInputs, out.data(), nbOutputs);
                return bytes > 0 ? static_cast<std::size_t>(bytes) : 0;
            } catch (...) {
                return 0;
            }
        }

        RustPlugin* plugin;
    };

    struct Runtime final : IPluginV3OneRuntime {
        explicit Runtime(RustPlugin* p) : plugin(p) {}

        std::int32_t onShapeChange(PluginTensorDesc const*, std::int32_t nbInputs,
                                   PluginTensorDesc const*, std::int32_t) noexcept override {
            plugin->nbInputs_ = nbInputs;
            return 0;
        }

        std::int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
                             void const* const* inputs, void* const* outputs, void* workspace,
                             cudaStream_t stream) noexcept override {
            try {
                std::vector<PluginTensor> in(plugin->nbInputs_);
                for (std::size_t i = 0; i < in.size(); ++i) {
                    in[i] = {const_cast<void*>(inputs[i]), inputDesc[i].dims,
                             static_cast<std::int32_t>(inputDesc[i].type)};
                }
                std::vector<PluginTensor> out(plugin->vtable_->outputCount(plugin->instance_));
                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = {outputs[i], outputDesc[i].dims,
                              static_cast<std::int32_t>(outputDesc[i].type)};
                }
                bool ok = plugin->vtable_->enqueue(
                    plugin->instance_, in.data(), static_cast<std::int32_t>(in.size()), out.data(),
                    static_cast<std::int32_t>(out.size()), workspace, stream);
                return ok ? 0 : 1;
            } catch (...) {
                return 1;
            }
        }

        IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
            return plugin->clone();
        }

        PluginFieldCollection const* getFieldsToSerialize() noexcept override {
            std::int32_t len = 0;
            const std::uint8_t* state = plugin->vtable_->state(plugin->instance_, &len);
            field_ = PluginField("state", state, PluginFieldType::kINT8, len);
            fields_.nbFields = len > 0 ? 1 : 0;
            fields_.fields = &field_;
            return &fields_;
        }

        RustPlugin* plugin;
        PluginField field_;
        PluginFieldCollection fields_;
    };

    std::string name_;
    std::string version_;
    const void* instance_;
    const RustPluginVTable* vtable_;
    std::int32_t nbInputs_ = 0;
    Core core_;
    Build build_;
    Runtime runtime_;
};

class RustPluginCreator final : public IPluginCreatorV3One {
public:
    RustPluginCreator(const char* name, const char* version, const void* factory,
                      const RustPluginVTable* vtable)
        : name_(name), version_(version), factory_(factory), vtable_(vtable) {}

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc,
                            TensorRTPhase) noexcept override {
        const std::uint8_t* state = nullptr;
        std::int32_t len = 0;
        for (std::int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i) {
            if (std::strcmp(fc->fields[i].name, "state") == 0) {
                state = static_cast<const std::uint8_t*>(fc->fields[i].data);
                len = fc->fields[i].length;
            }
        }
        const void* instance = vtable_->create(factory_, state, len);
        if (instance == nullptr) {
            return nullptr;
        }
        try {
            return new RustPlugin(name_, version_, instance, vtable_);
        } catch (...) {
            vtable_->release(instance);
            return nullptr;
        }
    }

    PluginFieldCollection const* getFieldNames() noexcept override { return &names_; }
    AsciiChar const* getPluginName() const noexcept override { return name_.c_str(); }
    AsciiChar const* getPluginVersion() const noexcept override { return version_.c_str(); }
    AsciiChar const* getPluginNamespace() const noexcept override { return ""; }

private:
    std::string name_;
    std::string version_;
    const void* factory_;
    const RustPluginVTable* vtable_;
    PluginFieldCollection names_{0, nullptr};
};

} // namespace

extern "C" {

// The creator lives as long as the process: the registry keeps a pointer to it.
bool trtRegisterRustPlugin(void* registry, const char* name, const char* version,
                           const void* factory, const void* vtable) noexcept {
    try {
        auto* r = static_cast<IPluginRegistry*>(registry);
        if (r->getCreator(name, version, "") != nullptr) {
            return false;
        }
        auto* creator = new RustPluginCreator(name, version, factory,
                                              static_cast<const RustPluginVTable*>(vtable));
        if (!r->registerCreator(*creator, "")) {
            delete creator;
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

// Creates a plugin from a V3 creator and adds it as a layer. The caller owns
// `*plugin` and destroys it after the network.
void* trtNetworkAddPlugin(void* network, void* creator, const char* name, void* const* inputs,
                          std::int32_t nbInputs, void* const* shapeInputs,
                          std::int32_t nbShapeInputs, const std::uint8_t* state,
                          std::int32_t stateLen, void** plugin) noexcept {
    *plugin = nullptr;
    if (creator_kind(creator) != kV3One) {
        return nullptr;
    }
    PluginField field("state", state, PluginFieldType::kINT8, stateLen);
    PluginFieldCollection fields{stateLen > 0 ? 1 : 0, &field};
    IPluginV3* created = static_cast<IPluginCreatorV3One*>(creator)->createPlugin(
        name, &fields, TensorRTPhase::kBUILD);
    if (created == nullptr) {
        return nullptr;
    }
    *plugin = created;
    return Out(asNetwork(network)->addPluginV3(reinterpret_cast<ITensor* const*>(inputs), nbInputs,
                                               reinterpret_cast<ITensor* const*>(shapeInputs),
                                               nbShapeInputs, *created));
}

void trtPluginDestroy(void* plugin) noexcept { delete static_cast<IPluginV3*>(plugin); }

// Returns a pointer to the registry's array of creators and writes the count.
void* const* trtPluginRegistryGetAllCreators(void* registry, std::int32_t* count) noexcept {
    return reinterpret_cast<void* const*>(
        static_cast<IPluginRegistry*>(registry)->getAllCreators(count));
}

void* trtPluginRegistryGetCreator(
    void* registry, const char* name, const char* version, const char* ns) noexcept {
    return static_cast<IPluginRegistry*>(registry)->getCreator(name, version, ns);
}

// `algorithm`: 0 = entropy (`IInt8EntropyCalibrator2`), 1 = min-max (`IInt8MinMaxCalibrator`).
// The result is an `IInt8Calibrator*` for `trtConfigSetInt8Calibrator`; free with
// `trtCalibratorDestroy` after the config and every build that used it are gone.
void* trtCalibratorCreate(std::int32_t algorithm, CalibratorCallbacks cb, void* user) noexcept {
    if (algorithm == 1) {
        return static_cast<IInt8Calibrator*>(
            new (std::nothrow) RustCalibrator<IInt8MinMaxCalibrator>(cb, user));
    }
    return static_cast<IInt8Calibrator*>(
        new (std::nothrow) RustCalibrator<IInt8EntropyCalibrator2>(cb, user));
}

void trtCalibratorDestroy(void* calibrator) noexcept {
    delete static_cast<IInt8Calibrator*>(calibrator);
}

// Implicit INT8 quantization is deprecated since TensorRT 10.1 but is still the way to calibrate.
void trtConfigSetInt8Calibrator(void* config, void* calibrator) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    asConfig(config)->setInt8Calibrator(static_cast<IInt8Calibrator*>(calibrator));
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

// Returns an opaque library handle, or null if the library could not be loaded.
void* trtPluginRegistryLoadLibrary(void* registry, const char* path) noexcept {
    return static_cast<IPluginRegistry*>(registry)->loadLibrary(path);
}

void trtPluginRegistryDeregisterLibrary(void* registry, void* handle) noexcept {
    static_cast<IPluginRegistry*>(registry)->deregisterLibrary(handle);
}

bool trtPluginRegistryDeregisterCreator(void* registry, void* creator) noexcept {
    return static_cast<IPluginRegistry*>(registry)->deregisterCreator(
        *static_cast<IPluginCreatorInterface*>(creator));
}

}  // extern "C"
