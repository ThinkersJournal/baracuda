// SPDX-License-Identifier: MIT OR Apache-2.0
use std::cell::RefCell;
use std::ffi::CString;
use std::marker::PhantomData;
use std::sync::Arc;

pub use baracuda_tensorrt::OptProfileSelector;
use baracuda_tensorrt::{DataType, Dims, Error, HostMemory, Logger, Result};
use baracuda_tensorrt_sys::{self as sys, builder as ffi};

/// Define a fieldless `#[repr(i32)]` enum whose discriminants are TensorRT's.
macro_rules! trt_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = $val:expr),* $(,)? }) => {
        $(#[$meta])*
        #[repr(i32)]
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
        pub enum $name {
            $($(#[$vmeta])* $variant = $val,)*
        }
    };
}

trt_enum! {
    /// `nvinfer1::ElementWiseOperation`.
    ElementWiseOp {
        /// `a + b`.
        Sum = 0,
        /// `a * b`.
        Prod = 1,
        /// `max(a, b)`.
        Max = 2,
        /// `min(a, b)`.
        Min = 3,
        /// `a - b`.
        Sub = 4,
        /// `a / b`.
        Div = 5,
        /// `a ^ b`.
        Pow = 6,
        /// Floor division.
        FloorDiv = 7,
        /// Logical and.
        And = 8,
        /// Logical or.
        Or = 9,
        /// Logical xor.
        Xor = 10,
        /// `a == b`.
        Equal = 11,
        /// `a > b`.
        Greater = 12,
        /// `a < b`.
        Less = 13,
    }
}

trt_enum! {
    /// `nvinfer1::ActivationType`.
    Activation {
        /// `max(0, x)`.
        Relu = 0,
        /// Logistic sigmoid.
        Sigmoid = 1,
        /// `tanh`.
        Tanh = 2,
        /// `x >= 0 ? x : alpha * x`.
        LeakyRelu = 3,
        /// `x >= 0 ? x : alpha * (exp(x) - 1)`.
        Elu = 4,
        /// Selu.
        Selu = 5,
        /// `x / (1 + |x|)`.
        Softsign = 6,
        /// `alpha * log(exp(beta * x) + 1)`.
        Softplus = 7,
        /// `max(alpha, min(beta, x))`.
        Clip = 8,
        /// `max(0, min(1, alpha * x + beta))`.
        HardSigmoid = 9,
        /// `alpha * tanh(beta * x)`.
        ScaledTanh = 10,
        /// `x > alpha ? x : 0`.
        ThresholdedRelu = 11,
        /// Exact (erf) GELU.
        GeluErf = 12,
        /// Tanh-approximate GELU.
        GeluTanh = 13,
    }
}

trt_enum! {
    /// `nvinfer1::UnaryOperation`.
    UnaryOp {
        /// `exp`.
        Exp = 0,
        /// Natural log.
        Log = 1,
        /// Square root.
        Sqrt = 2,
        /// Reciprocal.
        Recip = 3,
        /// Absolute value.
        Abs = 4,
        /// Negation.
        Neg = 5,
        /// Sine.
        Sin = 6,
        /// Cosine.
        Cos = 7,
        /// Tangent.
        Tan = 8,
        /// Hyperbolic sine.
        Sinh = 9,
        /// Hyperbolic cosine.
        Cosh = 10,
        /// Inverse sine.
        Asin = 11,
        /// Inverse cosine.
        Acos = 12,
        /// Inverse tangent.
        Atan = 13,
        /// Inverse hyperbolic sine.
        Asinh = 14,
        /// Inverse hyperbolic cosine.
        Acosh = 15,
        /// Inverse hyperbolic tangent.
        Atanh = 16,
        /// Ceiling.
        Ceil = 17,
        /// Floor.
        Floor = 18,
        /// Error function.
        Erf = 19,
        /// Logical not.
        Not = 20,
    }
}

trt_enum! {
    /// `nvinfer1::ReduceOperation`.
    ReduceOp {
        /// Sum.
        Sum = 0,
        /// Product.
        Prod = 1,
        /// Maximum.
        Max = 2,
        /// Minimum.
        Min = 3,
        /// Mean.
        Avg = 4,
    }
}

trt_enum! {
    /// `nvinfer1::TopKOperation`.
    TopKOp {
        /// Keep the largest elements, largest first.
        Max = 0,
        /// Keep the smallest elements, smallest first.
        Min = 1,
    }
}

trt_enum! {
    /// `nvinfer1::ScatterMode`.
    ScatterMode {
        /// ONNX `ScatterElements`, along axis 0.
        Element = 0,
        /// ONNX `ScatterND`.
        Nd = 1,
    }
}

trt_enum! {
    /// `nvinfer1::SampleMode`: what grid sampling does outside the input.
    SampleMode {
        /// Fail on an out-of-bounds coordinate.
        StrictBounds = 0,
        /// Wrap around.
        Wrap = 1,
        /// Clamp to the edge.
        Clamp = 2,
        /// Read zero.
        Fill = 3,
        /// Reflect.
        Reflect = 4,
    }
}

trt_enum! {
    /// `nvinfer1::BoundingBoxFormat`.
    BoxFormat {
        /// `(x1, y1, x2, y2)`, any two diagonal corners.
        CornerPairs = 0,
        /// `(x_center, y_center, width, height)`.
        CenterSizes = 1,
    }
}

trt_enum! {
    /// `nvinfer1::MatrixOperation`.
    MatrixOp {
        /// Use the operand as given.
        None = 0,
        /// Transpose the last two axes first.
        Transpose = 1,
        /// Treat the operand as a vector.
        Vector = 2,
    }
}

trt_enum! {
    /// `nvinfer1::InterpolationMode`.
    InterpolationMode {
        /// Nearest neighbour.
        Nearest = 0,
        /// Linear / bilinear / trilinear.
        Linear = 1,
        /// Bicubic (2-D).
        Cubic = 2,
    }
}

trt_enum! {
    /// `nvinfer1::PoolingType`.
    PoolingType {
        /// Maximum over the window.
        Max = 0,
        /// Average over the window.
        Average = 1,
        /// Blend of max and average pooling.
        MaxAverageBlend = 2,
    }
}

trt_enum! {
    /// `nvinfer1::MemoryPoolType`.
    MemoryPool {
        /// Scratch memory a layer may use while it runs.
        Workspace = 0,
        /// DLA managed SRAM.
        DlaManagedSram = 1,
        /// DLA local DRAM.
        DlaLocalDram = 2,
        /// DLA global DRAM.
        DlaGlobalDram = 3,
        /// Host memory the builder may use for tactics' timing caches.
        TacticSharedMemory = 5,
    }
}

trt_enum! {
    /// The `nvinfer1::BuilderFlag` values this crate exposes.
    BuilderFlag {
        /// Allow FP16 tactics (deprecated in TensorRT 10 in favour of a
        /// strongly typed network, but still honoured for weakly typed ones).
        Fp16 = 0,
        /// Allow INT8 tactics (see the calibration row of the roadmap).
        Int8 = 1,
        /// Add debug-tensor outputs.
        Debug = 2,
        /// Let layers fall back to the GPU when DLA cannot run them.
        GpuFallback = 3,
    }
}

/// `nvinfer1::NetworkDefinitionCreationFlag`s, as a bit set.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct NetworkFlags(pub u32);

impl NetworkFlags {
    /// No flags. TensorRT 10 networks are always explicit-batch.
    pub const NONE: Self = Self(0);
    /// Every tensor carries its own type; precision is not inferred.
    pub const STRONGLY_TYPED: Self = Self(1 << 1);
}

impl std::ops::BitOr for NetworkFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

fn nul_terminated(name: &str) -> Result<CString> {
    Ok(CString::new(name)?)
}

fn non_null<T>(ptr: *mut T, op: &'static str) -> Result<*mut T> {
    if ptr.is_null() {
        Err(Error::NullHandle { op })
    } else {
        Ok(ptr)
    }
}

/// An `IBuilder`: creates networks and configs and builds engines.
#[derive(Debug)]
pub struct Builder {
    raw: sys::trtIBuilder_t,
    // TensorRT keeps the logger pointer; it must outlive the builder and everything made from it.
    _logger: Arc<Logger>,
}

impl Builder {
    /// Create a builder that reports through `logger`.
    pub fn new(logger: Arc<Logger>) -> Result<Self> {
        // SAFETY: both functions were resolved from libnvinfer by the loader; the logger is the process-wide `ILogger*`, and the version is the library's own.
        let raw = unsafe {
            let t = sys::tensorrt()?;
            let version = (t.get_infer_lib_version()?)();
            (t.create_infer_builder()?)(logger.as_raw(), version)
        };
        Ok(Self {
            raw: non_null(raw, "createInferBuilder")?,
            _logger: logger,
        })
    }

    /// Create an empty network definition.
    pub fn create_network(&self, flags: NetworkFlags) -> Result<Network<'_>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtBuilderCreateNetwork(self.raw, flags.0) };
        Ok(Network {
            builder: self.raw,
            raw: non_null(raw, "createNetworkV2")?,
            weights: RefCell::new(Vec::new()),
            plugins: RefCell::new(Vec::new()),
            _builder: PhantomData,
        })
    }

    /// Create a build configuration.
    pub fn create_config(&self) -> Result<BuilderConfig<'_>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtBuilderCreateConfig(self.raw) };
        Ok(BuilderConfig {
            builder: self.raw,
            raw: non_null(raw, "createBuilderConfig")?,
            calibrator: RefCell::new(None),
            _builder: PhantomData,
        })
    }

    /// Create an optimization profile: the range of input shapes an engine
    /// built with dynamic (`-1`) dimensions has to support. The builder owns
    /// the profile; add it to a [`BuilderConfig`] with
    /// [`BuilderConfig::add_optimization_profile`].
    pub fn create_optimization_profile(&self) -> Result<OptimizationProfile<'_>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtBuilderCreateOptimizationProfile(self.raw) };
        Ok(OptimizationProfile {
            builder: self.raw,
            raw: non_null(raw, "createOptimizationProfile")?,
            _builder: PhantomData,
        })
    }

    /// Build `network` under `config` into a serialized engine plan.
    ///
    /// Fails with [`Error::NullHandle`] when TensorRT rejects the network
    /// (the logger receives the reason).
    pub fn build_serialized(
        &self,
        network: &Network<'_>,
        config: &BuilderConfig<'_>,
    ) -> Result<HostMemory> {
        if network.builder != self.raw || config.builder != self.raw {
            return Err(Error::Call {
                op: "buildSerializedNetwork: the network or config belongs to another builder",
            });
        }
        // SAFETY: `self.raw`, `network.raw` and `config.raw` are live handles (the network and config
        // borrow this builder); TensorRT reads them for the call and returns a new `IHostMemory*` or null.
        let raw = unsafe { ffi::trtBuilderBuildSerialized(self.raw, network.raw, config.raw) };
        let raw = non_null(raw, "buildSerializedNetwork")?;
        // SAFETY: TensorRT returned a fresh `IHostMemory*` that only this value owns.
        Ok(unsafe { HostMemory::from_raw(raw) })
    }

    /// Raw `IBuilder*`.
    pub fn as_raw(&self) -> sys::trtIBuilder_t {
        self.raw
    }
}

impl Drop for Builder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` came from the matching create call, is destroyed exactly once here, and nothing can still borrow it (children borrow `&self`).
        unsafe { ffi::trtBuilderDestroy(self.raw) };
    }
}

/// An `IBuilderConfig`.
#[derive(Debug)]
pub struct BuilderConfig<'b> {
    /// The `IBuilder*` that created this, to reject mixing builders.
    builder: sys::trtIBuilder_t,
    raw: sys::trtIBuilderConfig_t,
    /// The INT8 calibrator, kept alive until after `raw` is destroyed (fields drop after `Drop::drop`).
    calibrator: RefCell<Option<crate::calibration::Installed>>,
    _builder: PhantomData<&'b Builder>,
}

impl BuilderConfig<'_> {
    /// Cap `pool` at `bytes`.
    pub fn set_memory_pool_limit(&self, pool: MemoryPool, bytes: usize) {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigSetMemoryPoolLimit(self.raw, pool as i32, bytes) };
    }

    /// The current cap on `pool`, in bytes.
    pub fn memory_pool_limit(&self, pool: MemoryPool) -> usize {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigGetMemoryPoolLimit(self.raw, pool as i32) }
    }

    /// Let plugins share memory between an output and an input (`CustomPlugin::aliased_input`);
    /// TensorRT ignores it unless this is on (preview feature `kALIASED_PLUGIN_IO_10_03`).
    pub fn set_aliased_plugin_io(&self, on: bool) {
        // SAFETY: `self.raw` is a live config; 1 is `PreviewFeature::kALIASED_PLUGIN_IO_10_03`.
        unsafe { ffi::trtConfigSetPreviewFeature(self.raw, 1, on) };
    }

    /// Turn a builder flag on or off.
    pub fn set_flag(&self, flag: BuilderFlag, on: bool) {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigSetFlag(self.raw, flag as i32, on) };
    }

    /// Calibrate INT8 with `calibrator`: turns [`BuilderFlag::Int8`] on and installs it. The network has to be weakly
    /// typed (not [`NetworkFlags::STRONGLY_TYPED`]); give an input data type of `Float`. A second call replaces the first.
    ///
    /// The config keeps the calibrator until it is dropped, so build with this config while it is alive.
    pub fn set_int8_calibrator(
        &self,
        calibrator: Box<dyn crate::calibration::Int8Calibrator>,
        algorithm: crate::calibration::CalibrationAlgorithm,
    ) -> Result<()> {
        let installed = crate::calibration::Installed::new(calibrator, algorithm)?;
        self.set_flag(BuilderFlag::Int8, true);
        // SAFETY: `self.raw` is a live config and `installed.raw()` a live calibrator kept in `self.calibrator` until after the config is destroyed.
        unsafe { ffi::trtConfigSetInt8Calibrator(self.raw, installed.raw()) };
        *self.calibrator.borrow_mut() = Some(installed);
        Ok(())
    }

    /// Whether a builder flag is on.
    pub fn flag(&self, flag: BuilderFlag) -> bool {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigGetFlag(self.raw, flag as i32) }
    }

    /// Set the builder optimization level (0..=5; higher searches more tactics).
    pub fn set_optimization_level(&self, level: i32) {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigSetOptimizationLevel(self.raw, level) };
    }

    /// The builder optimization level.
    pub fn optimization_level(&self) -> i32 {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigGetOptimizationLevel(self.raw) }
    }

    /// Add `profile` to the build and return its index. Fails with
    /// [`Error::Call`] when the profile is not valid (min <= opt <= max for
    /// every dynamic input); the logger receives the reason.
    pub fn add_optimization_profile(&self, profile: &OptimizationProfile<'_>) -> Result<i32> {
        if profile.builder != self.builder {
            return Err(Error::Call {
                op: "addOptimizationProfile: the profile belongs to another builder",
            });
        }
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let index = unsafe { ffi::trtConfigAddOptimizationProfile(self.raw, profile.raw) };
        if index < 0 {
            return Err(Error::Call {
                op: "addOptimizationProfile",
            });
        }
        Ok(index)
    }

    /// Number of optimization profiles added so far.
    pub fn num_optimization_profiles(&self) -> i32 {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtConfigGetNbOptimizationProfiles(self.raw) }
    }

    /// Raw `IBuilderConfig*`.
    pub fn as_raw(&self) -> sys::trtIBuilderConfig_t {
        self.raw
    }
}

impl Drop for BuilderConfig<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.raw` came from the matching create call, is destroyed exactly once here, and nothing can still borrow it (children borrow `&self`).
        unsafe { ffi::trtConfigDestroy(self.raw) };
    }
}

/// An `IOptimizationProfile`: min / opt / max shapes for each dynamic input.
/// Owned by the [`Builder`] that created it.
#[derive(Debug)]
pub struct OptimizationProfile<'b> {
    /// The `IBuilder*` that created this, to reject mixing builders.
    builder: sys::trtIBuilder_t,
    raw: sys::trtIOptimizationProfile_t,
    _builder: PhantomData<&'b Builder>,
}

impl OptimizationProfile<'_> {
    /// Set the `selector` shape of the input `name`. Fails with [`Error::Call`]
    /// when TensorRT rejects it (unknown rank, a negative extent, ...).
    pub fn set_dimensions(
        &self,
        name: &str,
        selector: OptProfileSelector,
        dims: &Dims,
    ) -> Result<()> {
        let name = nul_terminated(name)?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        let ok = unsafe {
            ffi::trtProfileSetDimensions(self.raw, name.as_ptr(), selector as i32, &dims)
        };
        if ok {
            Ok(())
        } else {
            Err(Error::Call {
                op: "IOptimizationProfile::setDimensions",
            })
        }
    }

    /// The `selector` shape previously set for `name` (rank 0 if none).
    pub fn dimensions(&self, name: &str, selector: OptProfileSelector) -> Result<Dims> {
        let name = nul_terminated(name)?;
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        let raw = unsafe { ffi::trtProfileGetDimensions(self.raw, name.as_ptr(), selector as i32) };
        Ok(Dims::from_raw(raw))
    }

    /// Whether every dynamic input has consistent min / opt / max shapes (this
    /// can only be answered once the network's inputs are known at build time).
    pub fn is_valid(&self) -> bool {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtProfileIsValid(self.raw) }
    }

    /// Raw `IOptimizationProfile*`.
    pub fn as_raw(&self) -> sys::trtIOptimizationProfile_t {
        self.raw
    }
}

/// An `INetworkDefinition`.
///
/// Layers and tensors borrow the network. Constant weights are kept alive here
/// until the network is dropped, because TensorRT stores the pointer and reads
/// the bytes at build time.
#[derive(Debug)]
pub struct Network<'b> {
    /// The `IBuilder*` that created this, to reject mixing builders.
    builder: sys::trtIBuilder_t,
    raw: sys::trtINetworkDefinition_t,
    weights: RefCell<Vec<Box<[u8]>>>,
    /// Plugin objects this network's layers were made from.
    plugins: RefCell<Vec<*mut core::ffi::c_void>>,
    _builder: PhantomData<&'b Builder>,
}

impl Network<'_> {
    fn tensor<'a>(&'a self, raw: sys::trtITensor_t, op: &'static str) -> Result<Tensor<'a>> {
        Ok(Tensor {
            raw: non_null(raw, op)?,
            network: self.raw,
            _net: PhantomData,
        })
    }

    fn layer<'a>(&'a self, raw: sys::trtILayer_t, op: &'static str) -> Result<Layer<'a>> {
        Ok(Layer {
            raw: non_null(raw, op)?,
            network: self.raw,
            _net: PhantomData,
        })
    }

    /// The raw handle of `tensor`, if it belongs to this network.
    fn own(&self, tensor: &Tensor<'_>) -> Result<sys::trtITensor_t> {
        if tensor.network == self.raw {
            Ok(tensor.raw)
        } else {
            Err(Error::Call {
                op: "a tensor belongs to another network",
            })
        }
    }

    /// Add a network input.
    pub fn add_input<'a>(&'a self, name: &str, dtype: DataType, dims: &Dims) -> Result<Tensor<'a>> {
        let name = nul_terminated(name)?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        let raw = unsafe { ffi::trtNetworkAddInput(self.raw, name.as_ptr(), dtype as i32, &dims) };
        self.tensor(raw, "addInput")
    }

    /// Mark `tensor` as a network output.
    pub fn mark_output<'a>(&'a self, tensor: &Tensor<'a>) -> Result<()> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtNetworkMarkOutput(self.raw, self.own(tensor)?) };
        Ok(())
    }

    /// Number of network inputs.
    pub fn num_inputs(&self) -> i32 {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtNetworkGetNbInputs(self.raw) }
    }

    /// Network input `index` (for example, after an ONNX parse has created them).
    pub fn input<'a>(&'a self, index: i32) -> Result<Tensor<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkGetInput(self.raw, index) };
        self.tensor(raw, "getInput")
    }

    /// Network output `index`.
    pub fn output<'a>(&'a self, index: i32) -> Result<Tensor<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkGetOutput(self.raw, index) };
        self.tensor(raw, "getOutput")
    }

    /// Number of network outputs.
    pub fn num_outputs(&self) -> i32 {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtNetworkGetNbOutputs(self.raw) }
    }

    /// Number of layers.
    pub fn num_layers(&self) -> i32 {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtNetworkGetNbLayers(self.raw) }
    }

    /// `a <op> b`, elementwise with broadcasting.
    pub fn add_element_wise<'a>(
        &'a self,
        a: &Tensor<'a>,
        b: &Tensor<'a>,
        op: ElementWiseOp,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe {
            ffi::trtNetworkAddElementWise(self.raw, self.own(a)?, self.own(b)?, op as i32)
        };
        self.layer(raw, "addElementWise")
    }

    /// An activation. `alpha` / `beta` apply to the kinds that take them.
    pub fn add_activation<'a>(
        &'a self,
        input: &Tensor<'a>,
        kind: Activation,
        alpha: Option<f32>,
        beta: Option<f32>,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkAddActivation(self.raw, self.own(input)?, kind as i32) };
        let layer = self.layer(raw, "addActivation")?;
        if let Some(alpha) = alpha {
            // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
            unsafe { ffi::trtActivationSetAlpha(layer.raw, alpha) };
        }
        if let Some(beta) = beta {
            // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
            unsafe { ffi::trtActivationSetBeta(layer.raw, beta) };
        }
        Ok(layer)
    }

    /// A unary elementwise op.
    pub fn add_unary<'a>(&'a self, input: &Tensor<'a>, op: UnaryOp) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkAddUnary(self.raw, self.own(input)?, op as i32) };
        self.layer(raw, "addUnary")
    }

    /// Batched matrix multiply of the last two axes.
    pub fn add_matrix_multiply<'a>(
        &'a self,
        a: &Tensor<'a>,
        op_a: MatrixOp,
        b: &Tensor<'a>,
        op_b: MatrixOp,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe {
            ffi::trtNetworkAddMatrixMultiply(
                self.raw,
                self.own(a)?,
                op_a as i32,
                self.own(b)?,
                op_b as i32,
            )
        };
        self.layer(raw, "addMatrixMultiply")
    }

    /// A constant tensor of `dims` holding `values` (`f32`).
    pub fn add_constant_f32<'a>(&'a self, dims: &Dims, values: &[f32]) -> Result<Layer<'a>> {
        let bytes: Box<[u8]> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        self.add_constant_bytes(dims, DataType::Float, bytes, values.len())
    }

    /// A constant tensor of `dims` holding `values` (`i32`).
    pub fn add_constant_i32<'a>(&'a self, dims: &Dims, values: &[i32]) -> Result<Layer<'a>> {
        let bytes: Box<[u8]> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        self.add_constant_bytes(dims, DataType::Int32, bytes, values.len())
    }

    fn add_constant_bytes<'a>(
        &'a self,
        dims: &Dims,
        dtype: DataType,
        bytes: Box<[u8]>,
        count: usize,
    ) -> Result<Layer<'a>> {
        let elements: i64 = dims.as_slice().iter().product();
        if elements != count as i64 {
            return Err(Error::Call {
                op: "addConstant: value count does not match the dimensions",
            });
        }
        let ptr = bytes.as_ptr().cast();
        // The heap block does not move when the box moves into the Vec.
        self.weights.borrow_mut().push(bytes);
        let dims = dims.to_raw();
        let raw =
            // SAFETY: `ptr` points into the boxed buffer pushed onto `self.weights` just above, which lives until the network is dropped; `dims` is a local that outlives the call.
            unsafe { ffi::trtNetworkAddConstant(self.raw, &dims, dtype as i32, ptr, count as i64) };
        self.layer(raw, "addConstant")
    }

    /// A shuffle layer; configure it with [`Layer::set_reshape_dims`] and the
    /// transpose setters.
    pub fn add_shuffle<'a>(&'a self, input: &Tensor<'a>) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkAddShuffle(self.raw, self.own(input)?) };
        self.layer(raw, "addShuffle")
    }

    /// Reduce over the axes whose bits are set in `axes`.
    pub fn add_reduce<'a>(
        &'a self,
        input: &Tensor<'a>,
        op: ReduceOp,
        axes: u32,
        keep_dims: bool,
    ) -> Result<Layer<'a>> {
        let raw =
            // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
            unsafe { ffi::trtNetworkAddReduce(self.raw, self.own(input)?, op as i32, axes, keep_dims) };
        self.layer(raw, "addReduce")
    }

    /// The `k` largest or smallest elements along the one axis whose bit is set
    /// in `axes`. Output 0 holds the values in `op` order, output 1 their
    /// `Int32` positions along that axis. TensorRT allows only one of the last
    /// four dimensions, and `k` up to 3840.
    pub fn add_top_k<'a>(
        &'a self,
        input: &Tensor<'a>,
        op: TopKOp,
        k: i32,
        axes: u32,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and `input.raw` are live handles of this network.
        let raw = unsafe { ffi::trtNetworkAddTopK(self.raw, self.own(input)?, op as i32, k, axes) };
        self.layer(raw, "addTopK")
    }

    /// Running sum of `input` along `axis`, which may be negative to count from
    /// the back. `exclusive` leaves each element out of its own sum; `reverse`
    /// sums from the end.
    pub fn add_cumulative_sum<'a>(
        &'a self,
        input: &Tensor<'a>,
        axis: i32,
        exclusive: bool,
        reverse: bool,
    ) -> Result<Layer<'a>> {
        // TensorRT takes the axis as a constant scalar tensor.
        let axis = self.add_constant_i32(&Dims::new(&[]), &[axis])?.output(0)?;
        // `nvinfer1::CumulativeOperation::kSUM`, its only operation.
        let sum = 0;
        // SAFETY: `self.raw`, `input.raw` and `axis.raw` are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddCumulative(
                self.raw,
                self.own(input)?,
                self.own(&axis)?,
                sum,
                exclusive,
                reverse,
            )
        };
        self.layer(raw, "addCumulative")
    }

    /// `data` with `updates` written at the `Int32` positions in `indices`;
    /// `updates` has the type of `data`.
    pub fn add_scatter<'a>(
        &'a self,
        data: &Tensor<'a>,
        indices: &Tensor<'a>,
        updates: &Tensor<'a>,
        mode: ScatterMode,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and the three tensor handles are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddScatter(
                self.raw,
                self.own(data)?,
                self.own(indices)?,
                self.own(updates)?,
                mode as i32,
            )
        };
        self.layer(raw, "addScatter")
    }

    /// `(x - mean) / sqrt(variance + epsilon) * scale + bias`, with mean and
    /// variance taken over the axes whose bits are set in `axes`. `scale` and
    /// `bias` have the rank of `input` and broadcast to it.
    pub fn add_normalization<'a>(
        &'a self,
        input: &Tensor<'a>,
        scale: &Tensor<'a>,
        bias: &Tensor<'a>,
        axes: u32,
        epsilon: f32,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and the three tensor handles are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddNormalization(
                self.raw,
                self.own(input)?,
                self.own(scale)?,
                self.own(bias)?,
                axes,
                epsilon,
            )
        };
        self.layer(raw, "addNormalization")
    }

    /// One-hot encode the `Int32` or `Int64` `indices` along a new dimension of
    /// size `depth` inserted at `axis`. `values` is a two-element tensor,
    /// `[off, on]`, and sets the output type.
    pub fn add_one_hot<'a>(
        &'a self,
        indices: &Tensor<'a>,
        values: &Tensor<'a>,
        depth: i32,
        axis: i32,
    ) -> Result<Layer<'a>> {
        // TensorRT takes the depth as a constant scalar shape tensor.
        let depth = self
            .add_constant_i32(&Dims::new(&[]), &[depth])?
            .output(0)?;
        // SAFETY: `self.raw` and the three tensor handles are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddOneHot(
                self.raw,
                self.own(indices)?,
                self.own(values)?,
                self.own(&depth)?,
                axis,
            )
        };
        self.layer(raw, "addOneHot")
    }

    /// Reverse the first `lengths[b]` elements of batch entry `b` along
    /// `sequence_axis`; the rest stay in place. `lengths` is a 1-D `Int32` or
    /// `Int64` tensor with one entry per element of `batch_axis`. The two axes
    /// differ.
    pub fn add_reverse_sequence<'a>(
        &'a self,
        input: &Tensor<'a>,
        lengths: &Tensor<'a>,
        batch_axis: i32,
        sequence_axis: i32,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and both tensor handles are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddReverseSequence(
                self.raw,
                self.own(input)?,
                self.own(lengths)?,
                batch_axis,
                sequence_axis,
            )
        };
        self.layer(raw, "addReverseSequence")
    }

    /// ONNX `GridSample`: read `input` (`NCHW`) at the positions in `grid`
    /// (`N`, height, width, 2), whose last axis holds `x` then `y`, each in
    /// `[-1, 1]`. `align_corners` puts -1 and 1 on the centers of the corner
    /// pixels rather than on the image edges.
    pub fn add_grid_sample<'a>(
        &'a self,
        input: &Tensor<'a>,
        grid: &Tensor<'a>,
        interpolation: InterpolationMode,
        align_corners: bool,
        outside: SampleMode,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and both tensor handles are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddGridSample(
                self.raw,
                self.own(input)?,
                self.own(grid)?,
                interpolation as i32,
                align_corners,
                outside as i32,
            )
        };
        self.layer(raw, "addGridSample")
    }

    /// Positions of the non-zero elements of `input`. Output 0 is `Int32`
    /// `[rank, count]` and output 1 the count. `count` depends on the data: bind
    /// output 0 with `ExecutionContext::set_bounded_output`.
    pub fn add_non_zero<'a>(&'a self, input: &Tensor<'a>) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and `input.raw` are live handles of this network.
        let raw = unsafe { ffi::trtNetworkAddNonZero(self.raw, self.own(input)?) };
        self.layer(raw, "addNonZero")
    }

    /// Non-maximum suppression per batch entry and class. `boxes` is
    /// `[batch, n, 4]` or `[batch, n, classes, 4]`, `scores` `[batch, n,
    /// classes]`. A box is kept if its score exceeds `score_threshold` and its
    /// overlap with each better box of its class is at most `iou_threshold`, up
    /// to `max_per_class`. Output 0 is `Int32` `[count, 3]` rows of `(batch,
    /// class, box)` and output 1 the count: bind output 0 with
    /// `ExecutionContext::set_bounded_output`.
    pub fn add_nms<'a>(
        &'a self,
        boxes: &Tensor<'a>,
        scores: &Tensor<'a>,
        max_per_class: i32,
        iou_threshold: f32,
        score_threshold: f32,
        format: BoxFormat,
    ) -> Result<Layer<'a>> {
        // TensorRT takes the three limits as constant scalar tensors.
        let scalar = Dims::new(&[]);
        let max = self
            .add_constant_i32(&scalar, &[max_per_class])?
            .output(0)?;
        let iou = self
            .add_constant_f32(&scalar, &[iou_threshold])?
            .output(0)?;
        let score = self
            .add_constant_f32(&scalar, &[score_threshold])?
            .output(0)?;
        // SAFETY: `self.raw` and every tensor handle are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddNms(
                self.raw,
                self.own(boxes)?,
                self.own(scores)?,
                self.own(&max)?,
                self.own(&iou)?,
                self.own(&score)?,
                format as i32,
            )
        };
        self.layer(raw, "addNMS")
    }

    /// A layer from the plugin creator registered as `name` / `version` in the
    /// default namespace, such as one from
    /// [`baracuda_tensorrt::register_plugin`], built from `state`.
    pub fn add_plugin<'a>(
        &'a self,
        name: &str,
        version: &str,
        inputs: &[&Tensor<'a>],
        state: &[u8],
    ) -> Result<Layer<'a>> {
        self.add_plugin_with_shape_inputs(name, version, inputs, &[], state)
    }

    /// [`Network::add_plugin`] with shape inputs: `Int32` shape tensors whose values the
    /// plugin reads when it works out output sizes (`DimSource::ShapeInput`).
    pub fn add_plugin_with_shape_inputs<'a>(
        &'a self,
        name: &str,
        version: &str,
        inputs: &[&Tensor<'a>],
        shape_inputs: &[&Tensor<'a>],
        state: &[u8],
    ) -> Result<Layer<'a>> {
        let registry = baracuda_tensorrt::PluginRegistry::global()?;
        let name = nul_terminated(name)?;
        let version = nul_terminated(version)?;
        // SAFETY: the registry is live and the strings are NUL-terminated `CString`s.
        let creator = unsafe {
            sys::registry::trtPluginRegistryGetCreator(
                registry.as_raw(),
                name.as_ptr(),
                version.as_ptr(),
                c"".as_ptr(),
            )
        };
        if creator.is_null() {
            return Err(Error::Call {
                op: "no plugin creator of that name and version",
            });
        }
        let inputs = inputs
            .iter()
            .map(|t| self.own(t))
            .collect::<Result<Vec<_>>>()?;
        let shape_inputs = shape_inputs
            .iter()
            .map(|t| self.own(t))
            .collect::<Result<Vec<_>>>()?;
        let (Ok(n), Ok(n_shape), Ok(len)) = (
            i32::try_from(inputs.len()),
            i32::try_from(shape_inputs.len()),
            i32::try_from(state.len()),
        ) else {
            return Err(Error::Call {
                op: "addPluginV3: too many inputs or state bytes",
            });
        };
        let mut plugin = core::ptr::null_mut();
        // SAFETY: the network, creator and tensors are live; the arrays have the stated
        // lengths and `plugin` is writable.
        let raw = unsafe {
            ffi::trtNetworkAddPlugin(
                self.raw,
                creator,
                name.as_ptr(),
                inputs.as_ptr(),
                n,
                shape_inputs.as_ptr(),
                n_shape,
                state.as_ptr(),
                len,
                &mut plugin,
            )
        };
        if !plugin.is_null() {
            self.plugins.borrow_mut().push(plugin);
        }
        self.layer(raw, "addPluginV3")
    }

    /// Softmax over the axes whose bits are set in `axes`.
    pub fn add_softmax<'a>(&'a self, input: &Tensor<'a>, axes: u32) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkAddSoftMax(self.raw, self.own(input)?) };
        let layer = self.layer(raw, "addSoftMax")?;
        unsafe { ffi::trtSoftMaxSetAxes(layer.raw, axes) };
        Ok(layer)
    }

    /// Concatenate `inputs` (at most 64) along an axis chosen with
    /// [`Layer::set_concat_axis`] (the default is axis 0).
    pub fn add_concatenation<'a>(&'a self, inputs: &[&Tensor<'a>]) -> Result<Layer<'a>> {
        if inputs.is_empty() || inputs.len() > 64 {
            return Err(Error::Call {
                op: "addConcatenation: need 1..=64 inputs",
            });
        }
        let raws = inputs
            .iter()
            .map(|t| self.own(t))
            .collect::<Result<Vec<sys::trtITensor_t>>>()?;
        let raw =
            // SAFETY: `raws` holds `raws.len()` live tensor handles of this network and is valid for the call.
            unsafe { ffi::trtNetworkAddConcatenation(self.raw, raws.as_ptr(), raws.len() as i32) };
        self.layer(raw, "addConcatenation")
    }

    /// Convert to `dtype`.
    pub fn add_cast<'a>(&'a self, input: &Tensor<'a>, dtype: DataType) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkAddCast(self.raw, self.own(input)?, dtype as i32) };
        self.layer(raw, "addCast")
    }

    /// An identity layer.
    pub fn add_identity<'a>(&'a self, input: &Tensor<'a>) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtNetworkAddIdentity(self.raw, self.own(input)?) };
        self.layer(raw, "addIdentity")
    }

    /// An N-d convolution over `input` (`[N, C, spatial...]`). `kernel` holds
    /// the `f32` weights laid out `[num_output_maps, C / groups, kernel_size...]`;
    /// `bias` is one value per output map, or `None`. Configure stride,
    /// padding, dilation and groups with the `Layer::set_conv_*` setters.
    pub fn add_convolution<'a>(
        &'a self,
        input: &Tensor<'a>,
        num_output_maps: i64,
        kernel_size: &Dims,
        kernel: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Layer<'a>> {
        let (kernel_ptr, kernel_count) = self.hold_f32(kernel);
        let (bias_ptr, bias_count) = match bias {
            Some(b) => self.hold_f32(b),
            None => (std::ptr::null(), 0),
        };
        let size = kernel_size.to_raw();
        let raw =
            // SAFETY: the weight pointers point into boxed buffers held in `self.weights` until the network drops (or are null with count 0); `size` is a local that outlives the call.
            unsafe {
                ffi::trtNetworkAddConvolutionNd(
                    self.raw,
                    self.own(input)?,
                    num_output_maps,
                    &size,
                    kernel_ptr,
                    kernel_count,
                    bias_ptr,
                    bias_count,
                )
            };
        self.layer(raw, "addConvolutionNd")
    }

    /// An N-d transposed convolution over `input` (`[N, C, spatial...]`).
    /// `kernel` holds the `f32` weights laid out
    /// `[C, num_output_maps / groups, kernel_size...]`; `bias` is one value per
    /// output map, or `None`. Configure stride, padding, dilation and groups
    /// with the `Layer::set_deconv_*` setters.
    pub fn add_deconvolution<'a>(
        &'a self,
        input: &Tensor<'a>,
        num_output_maps: i64,
        kernel_size: &Dims,
        kernel: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Layer<'a>> {
        let (kernel_ptr, kernel_count) = self.hold_f32(kernel);
        let (bias_ptr, bias_count) = match bias {
            Some(b) => self.hold_f32(b),
            None => (std::ptr::null(), 0),
        };
        let size = kernel_size.to_raw();
        let raw =
            // SAFETY: the weight pointers point into boxed buffers held in `self.weights` until the network drops (or are null with count 0); `size` is a local that outlives the call.
            unsafe {
                ffi::trtNetworkAddDeconvolutionNd(
                    self.raw,
                    self.own(input)?,
                    num_output_maps,
                    &size,
                    kernel_ptr,
                    kernel_count,
                    bias_ptr,
                    bias_count,
                )
            };
        self.layer(raw, "addDeconvolutionNd")
    }

    /// Gather along `axis` of `data` the entries named by `indices` (an `Int32` or
    /// `Int64` tensor): the output replaces `data`'s `axis` dimension with the
    /// shape of `indices`. Default gather mode; no elementwise batch dimensions.
    pub fn add_gather<'a>(
        &'a self,
        data: &Tensor<'a>,
        indices: &Tensor<'a>,
        axis: i32,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw`, `data.raw` and `indices.raw` are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddGather(self.raw, self.own(data)?, self.own(indices)?, axis)
        };
        self.layer(raw, "addGather")
    }

    /// Elementwise choice: where `condition` (a `Bool` tensor) is true take
    /// `then_input`, otherwise `else_input`. The three broadcast to one shape.
    pub fn add_select<'a>(
        &'a self,
        condition: &Tensor<'a>,
        then_input: &Tensor<'a>,
        else_input: &Tensor<'a>,
    ) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and the three tensor handles are live handles of this network.
        let raw = unsafe {
            ffi::trtNetworkAddSelect(
                self.raw,
                self.own(condition)?,
                self.own(then_input)?,
                self.own(else_input)?,
            )
        };
        self.layer(raw, "addSelect")
    }

    /// A resize layer. Set the target shape with [`Layer::set_resize_output_dims`]
    /// and the interpolation with [`Layer::set_resize_mode`] (default nearest).
    pub fn add_resize<'a>(&'a self, input: &Tensor<'a>) -> Result<Layer<'a>> {
        // SAFETY: `self.raw` and `input.raw` are live handles of this network.
        let raw = unsafe { ffi::trtNetworkAddResize(self.raw, self.own(input)?) };
        self.layer(raw, "addResize")
    }

    /// A static slice: `size` elements per axis starting at `start`, stepping by
    /// `stride` (all three have the input's rank). Out-of-range reads are an
    /// error at build time (the default `SampleMode::kSTRICT_BOUNDS`).
    pub fn add_slice<'a>(
        &'a self,
        input: &Tensor<'a>,
        start: &Dims,
        size: &Dims,
        stride: &Dims,
    ) -> Result<Layer<'a>> {
        let (start, size, stride) = (start.to_raw(), size.to_raw(), stride.to_raw());
        let raw =
            // SAFETY: `self.raw` and `input.raw` are live handles of this network; the three dims are locals that outlive the call.
            unsafe { ffi::trtNetworkAddSlice(self.raw, self.own(input)?, &start, &size, &stride) };
        self.layer(raw, "addSlice")
    }

    /// An N-d pooling layer with the given window; stride defaults to 1 (set it
    /// with [`Layer::set_pool_stride`]).
    pub fn add_pooling<'a>(
        &'a self,
        input: &Tensor<'a>,
        kind: PoolingType,
        window_size: &Dims,
    ) -> Result<Layer<'a>> {
        let size = window_size.to_raw();
        let raw =
            // SAFETY: `self.raw` and `input.raw` are live handles of this network; `size` is a local that outlives the call.
            unsafe { ffi::trtNetworkAddPoolingNd(self.raw, self.own(input)?, kind as i32, &size) };
        self.layer(raw, "addPoolingNd")
    }

    /// Keep `values` alive for the network's lifetime; return pointer and count.
    fn hold_f32(&self, values: &[f32]) -> (*const std::ffi::c_void, i64) {
        let bytes: Box<[u8]> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let ptr = bytes.as_ptr().cast();
        // The heap block does not move when the box moves into the Vec.
        self.weights.borrow_mut().push(bytes);
        (ptr, values.len() as i64)
    }

    /// Raw `INetworkDefinition*`.
    pub fn as_raw(&self) -> sys::trtINetworkDefinition_t {
        self.raw
    }
}

impl Drop for Network<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.raw` came from the matching create call, is destroyed exactly once here, and nothing can still borrow it (children borrow `&self`).
        unsafe { ffi::trtNetworkDestroy(self.raw) };
        for plugin in self.plugins.get_mut().drain(..) {
            // SAFETY: we created it, and the network that referred to it is gone.
            unsafe { ffi::trtPluginDestroy(plugin) };
        }
    }
}

/// A tensor inside a [`Network`].
#[derive(Debug, Copy, Clone)]
pub struct Tensor<'n> {
    network: sys::trtINetworkDefinition_t,
    raw: sys::trtITensor_t,
    _net: PhantomData<&'n ()>,
}

impl Tensor<'_> {
    /// Name the tensor (network inputs and outputs are bound by name at run time).
    pub fn set_name(&self, name: &str) -> Result<()> {
        let name = nul_terminated(name)?;
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        unsafe { ffi::trtTensorSetName(self.raw, name.as_ptr()) };
        Ok(())
    }

    /// The tensor's name.
    pub fn name(&self) -> String {
        // SAFETY: TensorRT returns a NUL-terminated string that stays valid while the tensor lives (a null pointer is handled above).
        let p = unsafe { ffi::trtTensorGetName(self.raw) };
        if p.is_null() {
            return String::new();
        }
        // SAFETY: TensorRT returns a NUL-terminated string that stays valid while the tensor lives (a null pointer is handled above).
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }

    /// The tensor's dimensions (`-1` marks a dynamic axis).
    pub fn dimensions(&self) -> Dims {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        Dims::from_raw(unsafe { ffi::trtTensorGetDimensions(self.raw) })
    }

    /// The tensor's element type, or `None` if TensorRT reports a type this
    /// crate does not know.
    pub fn data_type(&self) -> Option<DataType> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        Some(match unsafe { ffi::trtTensorGetType(self.raw) } {
            0 => DataType::Float,
            1 => DataType::Half,
            2 => DataType::Int8,
            3 => DataType::Int32,
            4 => DataType::Bool,
            5 => DataType::Uint8,
            6 => DataType::Fp8,
            7 => DataType::BFloat16,
            8 => DataType::Int64,
            9 => DataType::Int4,
            10 => DataType::Fp4,
            _ => return None,
        })
    }

    /// Raw `ITensor*`.
    pub fn as_raw(&self) -> sys::trtITensor_t {
        self.raw
    }
}

/// The `nvinfer1::LayerType` values that [`Layer`]'s setters require.
#[repr(i32)]
#[derive(Copy, Clone)]
enum LayerKind {
    Convolution = 0,
    Pooling = 3,
    Deconvolution = 7,
    Concatenation = 8,
    Shuffle = 13,
    Resize = 25,
}

/// A layer inside a [`Network`].
///
/// The `set_*` methods return [`Error::Call`] when the layer is of another kind.
#[derive(Debug, Copy, Clone)]
pub struct Layer<'n> {
    network: sys::trtINetworkDefinition_t,
    raw: sys::trtILayer_t,
    _net: PhantomData<&'n ()>,
}

impl<'n> Layer<'n> {
    /// Number of output tensors.
    pub fn num_outputs(&self) -> i32 {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        unsafe { ffi::trtLayerGetNbOutputs(self.raw) }
    }

    /// Output tensor `index`.
    pub fn output(&self, index: i32) -> Result<Tensor<'n>> {
        // SAFETY: `self.raw` and every tensor / layer / profile handle passed are live, non-null handles of the same network or builder; the borrow checker ties their lifetimes to `self`.
        let raw = unsafe { ffi::trtLayerGetOutput(self.raw, index) };
        Ok(Tensor {
            raw: non_null(raw, "ILayer::getOutput")?,
            network: self.network,
            _net: PhantomData,
        })
    }

    /// Each setter checks the layer kind first.
    fn expect_kind(&self, kind: LayerKind, op: &'static str) -> Result<()> {
        // SAFETY: the handle is live (owned by `self`).
        if unsafe { ffi::trtLayerGetType(self.raw) } == kind as i32 {
            Ok(())
        } else {
            Err(Error::Call { op })
        }
    }

    /// Name the layer (shows up in TensorRT's logs and profiles).
    pub fn set_name(&self, name: &str) -> Result<()> {
        let name = nul_terminated(name)?;
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        unsafe { ffi::trtLayerSetName(self.raw, name.as_ptr()) };
        Ok(())
    }

    /// For a concatenation layer: the axis to concatenate along.
    pub fn set_concat_axis(&self, axis: i32) -> Result<()> {
        self.expect_kind(
            LayerKind::Concatenation,
            "set_concat_axis on a layer that is not a concatenation layer",
        )?;
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        unsafe { ffi::trtConcatenationSetAxis(self.raw, axis) };
        Ok(())
    }

    /// For a convolution layer: the stride, one entry per spatial axis.
    pub fn set_conv_stride(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Convolution,
            "set_conv_stride on a layer that is not a convolution layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtConvolutionSetStrideNd(self.raw, &dims) };
        Ok(())
    }

    /// For a convolution layer: symmetric padding, one entry per spatial axis.
    pub fn set_conv_padding(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Convolution,
            "set_conv_padding on a layer that is not a convolution layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtConvolutionSetPaddingNd(self.raw, &dims) };
        Ok(())
    }

    /// For a convolution layer: the dilation, one entry per spatial axis.
    pub fn set_conv_dilation(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Convolution,
            "set_conv_dilation on a layer that is not a convolution layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtConvolutionSetDilationNd(self.raw, &dims) };
        Ok(())
    }

    /// For a convolution layer: the number of groups.
    pub fn set_conv_num_groups(&self, groups: i64) -> Result<()> {
        self.expect_kind(
            LayerKind::Convolution,
            "set_conv_num_groups on a layer that is not a convolution layer",
        )?;
        // SAFETY: the handle is live (owned by `self`).
        unsafe { ffi::trtConvolutionSetNbGroups(self.raw, groups) };
        Ok(())
    }

    /// For a deconvolution layer: the stride, one entry per spatial axis.
    pub fn set_deconv_stride(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Deconvolution,
            "set_deconv_stride on a layer that is not a deconvolution layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtDeconvolutionSetStrideNd(self.raw, &dims) };
        Ok(())
    }

    /// For a deconvolution layer: symmetric padding, one entry per spatial axis.
    pub fn set_deconv_padding(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Deconvolution,
            "set_deconv_padding on a layer that is not a deconvolution layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtDeconvolutionSetPaddingNd(self.raw, &dims) };
        Ok(())
    }

    /// For a deconvolution layer: the dilation, one entry per spatial axis.
    pub fn set_deconv_dilation(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Deconvolution,
            "set_deconv_dilation on a layer that is not a deconvolution layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtDeconvolutionSetDilationNd(self.raw, &dims) };
        Ok(())
    }

    /// For a deconvolution layer: the number of groups.
    pub fn set_deconv_num_groups(&self, groups: i64) -> Result<()> {
        self.expect_kind(
            LayerKind::Deconvolution,
            "set_deconv_num_groups on a layer that is not a deconvolution layer",
        )?;
        // SAFETY: the handle is live (owned by `self`).
        unsafe { ffi::trtDeconvolutionSetNbGroups(self.raw, groups) };
        Ok(())
    }

    /// For a resize layer: the output shape (same rank as the input).
    pub fn set_resize_output_dims(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Resize,
            "set_resize_output_dims on a layer that is not a resize layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtResizeSetOutputDimensions(self.raw, &dims) };
        Ok(())
    }

    /// For a resize layer: the interpolation mode.
    pub fn set_resize_mode(&self, mode: InterpolationMode) -> Result<()> {
        self.expect_kind(
            LayerKind::Resize,
            "set_resize_mode on a layer that is not a resize layer",
        )?;
        // SAFETY: the handle is live (owned by `self`).
        unsafe { ffi::trtResizeSetMode(self.raw, mode as i32) };
        Ok(())
    }

    /// For a pooling layer: the stride, one entry per spatial axis.
    pub fn set_pool_stride(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Pooling,
            "set_pool_stride on a layer that is not a pooling layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtPoolingSetStrideNd(self.raw, &dims) };
        Ok(())
    }

    /// For a pooling layer: symmetric padding, one entry per spatial axis.
    pub fn set_pool_padding(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Pooling,
            "set_pool_padding on a layer that is not a pooling layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); `dims` is a local that outlives the call.
        unsafe { ffi::trtPoolingSetPaddingNd(self.raw, &dims) };
        Ok(())
    }

    /// For a shuffle layer: reshape to `dims` (`-1` infers one axis).
    pub fn set_reshape_dims(&self, dims: &Dims) -> Result<()> {
        self.expect_kind(
            LayerKind::Shuffle,
            "set_reshape_dims on a layer that is not a shuffle layer",
        )?;
        let dims = dims.to_raw();
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        unsafe { ffi::trtShuffleSetReshapeDims(self.raw, &dims) };
        Ok(())
    }

    /// For a shuffle layer: permute axes before the reshape. `order` lists the
    /// source axis for each output axis; missing entries default to identity.
    pub fn set_first_transpose(&self, order: &[i32]) -> Result<()> {
        self.expect_kind(
            LayerKind::Shuffle,
            "set_first_transpose on a layer that is not a shuffle layer",
        )?;
        let order = permutation(order);
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        unsafe { ffi::trtShuffleSetFirstTranspose(self.raw, order.as_ptr()) };
        Ok(())
    }

    /// For a shuffle layer: permute axes after the reshape.
    pub fn set_second_transpose(&self, order: &[i32]) -> Result<()> {
        self.expect_kind(
            LayerKind::Shuffle,
            "set_second_transpose on a layer that is not a shuffle layer",
        )?;
        let order = permutation(order);
        // SAFETY: the handle is live (owned by `self`); each pointer argument is a NUL-terminated `CString` or a local that outlives the call.
        unsafe { ffi::trtShuffleSetSecondTranspose(self.raw, order.as_ptr()) };
        Ok(())
    }

    /// Raw `ILayer*`.
    pub fn as_raw(&self) -> sys::trtILayer_t {
        self.raw
    }
}

fn permutation(order: &[i32]) -> [i32; sys::TRT_MAX_DIMS] {
    let mut out = [0i32; sys::TRT_MAX_DIMS];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = order.get(i).copied().unwrap_or(i as i32);
    }
    out
}
