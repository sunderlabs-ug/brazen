// Copyright 2026 Sunderlabs UG. Licensed under the Apache License, Version 2.0.
//
// Lean Metal runtime of Brazen (module brazen._metal). Kernels are compiled at run time from
// Metal source strings the Python package assembles. Buffers live in shared unified memory and
// are exposed to NumPy without copies. A "program" is a pre-recorded list of dispatches
// (kernel, grid, threadgroup, constants) stored natively, so many simulation steps are one
// command buffer with no per-dispatch Python work. Every dispatch is followed by a buffer
// memory barrier.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#import <Metal/Metal.h>
#include <vector>

#include "metal_dlpack.h"

struct Dispatch {
    id<MTLComputePipelineState> pipeline;
    MTLSize groups, threads;
    int indirect = -1;
    Py_ssize_t offset = 0;
    std::vector<uint8_t> constants;
};

struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
    NSMutableArray<id<MTLBuffer>> *buffers;
    std::vector<std::vector<Dispatch>> programs;
};

static const int CONSTANTS_INDEX = 30;

static Context *owner(PyObject *capsule) { return (Context *)PyCapsule_GetPointer(capsule, "brazen.MetalContext"); }

static void destroy(PyObject *capsule) {
    Context *c = owner(capsule);
    if (!c) return;
    delete c;
}

static PyObject *failure(NSString *message) {
    PyErr_SetString(PyExc_RuntimeError, message.UTF8String);
    return nullptr;
}

static PyObject *create(PyObject *, PyObject *args) {
    const char *source;
    PyObject *sizes;
    if (!PyArg_ParseTuple(args, "sO", &source, &sizes)) return nullptr;
    PyObject *seq = PySequence_Fast(sizes, "expected a sequence of buffer sizes in bytes");
    if (!seq) return nullptr;
    std::vector<size_t> lengths;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i) {
        Py_ssize_t n = PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(seq, i));
        if (n < 4) { Py_DECREF(seq); PyErr_SetString(PyExc_ValueError, "buffer size must be >= 4 bytes"); return nullptr; }
        lengths.push_back((size_t)n);
    }
    Py_DECREF(seq);
    if (lengths.size() > CONSTANTS_INDEX) { PyErr_SetString(PyExc_ValueError, "at most 30 buffers"); return nullptr; }
    @autoreleasepool {
        Context *c = new Context();
        c->device = MTLCreateSystemDefaultDevice();
        if (!c->device) { delete c; return failure(@"no Metal device"); }
        c->queue = [c->device newCommandQueue];
        c->pipelines = [NSMutableDictionary dictionary];
        c->buffers = [NSMutableArray array];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.languageVersion = MTLLanguageVersion3_1;
        NSError *error = nil;
        id<MTLLibrary> library = [c->device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                         options:options error:&error];
        if (!library) { delete c; return failure(error.localizedDescription ?: @"Metal compile failed"); }
        for (size_t n : lengths) {
            id<MTLBuffer> b = [c->device newBufferWithLength:n options:MTLResourceStorageModeShared];
            if (!b) { delete c; return failure(@"Metal buffer allocation failed"); }
            memset(b.contents, 0, b.length);
            [c->buffers addObject:b];
        }
        for (NSString *name in library.functionNames) {
            id<MTLFunction> f = [library newFunctionWithName:name];
            id<MTLComputePipelineState> p = [c->device newComputePipelineStateWithFunction:f error:&error];
            if (!p) { delete c; return failure(error.localizedDescription); }
            c->pipelines[name] = p;
        }
        return PyCapsule_New(c, "brazen.MetalContext", destroy);
    }
}

// Grow both collision lists atomically from the caller's perspective. State,
// scratch, MLX views and compiled pipelines stay on the original context.
static PyObject *resize_work(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t bytes;
    if (!PyArg_ParseTuple(args, "On", &capsule, &bytes)) return nullptr;
    Context *c = owner(capsule);
    if (!c) return nullptr;
    if (c->buffers.count <= 26 || bytes <= 0 || size_t(bytes) <= c->buffers[19].length ||
        size_t(bytes) > c->device.maxBufferLength) return failure(@"invalid collision work buffer size");
    @autoreleasepool {
        id<MTLBuffer> work = [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> temp = [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!work || !temp) return failure(@"Metal collision work buffer allocation failed");
        c->buffers[19] = work;
        c->buffers[26] = temp;
        Py_RETURN_NONE;
    }
}

static void release_view(PyObject *capsule) {
    CFRelease(PyCapsule_GetPointer(capsule, "brazen.MetalBuffer"));
}

static PyObject *view(PyObject *, PyObject *args) {
    PyObject *capsule;
    int index;
    const char *kind;
    if (!PyArg_ParseTuple(args, "Ois", &capsule, &index, &kind)) return nullptr;
    Context *c = owner(capsule);
    if (!c) return nullptr;
    if (index < 0 || index >= (int)c->buffers.count) { PyErr_SetString(PyExc_IndexError, "buffer index"); return nullptr; }
    int type = kind[0] == 'f' ? NPY_FLOAT32 : kind[0] == 'i' ? NPY_INT32 : kind[0] == 'u' ? NPY_UINT32 : -1;
    if (type < 0 || kind[1]) { PyErr_SetString(PyExc_ValueError, "kind must be 'f', 'i' or 'u'"); return nullptr; }
    id<MTLBuffer> b = c->buffers[index];
    npy_intp size = b.length / 4;
    PyArrayObject *array = (PyArrayObject *)PyArray_SimpleNewFromData(1, &size, type, b.contents);
    if (!array) return nullptr;
    // Retain the actual allocation, including views taken before a work-list resize.
    PyObject *base = PyCapsule_New((__bridge void *)b, "brazen.MetalBuffer", release_view);
    if (!base) { Py_DECREF(array); return nullptr; }
    CFRetain((__bridge CFTypeRef)b);
    if (PyArray_SetBaseObject(array, base) < 0) { Py_DECREF(array); return nullptr; }
    return (PyObject *)array;
}

static PyObject *dlpack_view(PyObject *, PyObject *args) {
    PyObject *capsule;
    int index;
    Py_ssize_t rows, cols, stride, offset;
    if (!PyArg_ParseTuple(args, "Oinnnn", &capsule, &index, &rows, &cols, &stride, &offset)) return nullptr;
    Context *c = owner(capsule);
    if (!c) return nullptr;
    if (index < 0 || index >= (int)c->buffers.count) {
        PyErr_SetString(PyExc_IndexError, "buffer index");
        return nullptr;
    }
    return brazen_dlpack::view(c->buffers[index], rows, cols, stride, offset);
}

static int parse_size(PyObject *t, MTLSize *out) {
    Py_ssize_t x, y, z;
    if (!PyArg_ParseTuple(t, "nnn", &x, &y, &z)) return 0;
    if (x < 1 || y < 1 || z < 1) { PyErr_SetString(PyExc_ValueError, "grid and group sizes must be >= 1"); return 0; }
    *out = MTLSizeMake(x, y, z);
    return 1;
}

/* program(ctx, [(kernel, (gx,gy,gz), (tx,ty,tz), constants_bytes[, indirect_buffer, offset]), ...]) -> program id */
static PyObject *program(PyObject *, PyObject *args) {
    PyObject *capsule, *commands;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &commands)) return nullptr;
    Context *c = owner(capsule);
    if (!c) return nullptr;
    PyObject *seq = PySequence_Fast(commands, "expected a sequence of dispatches");
    if (!seq) return nullptr;
    std::vector<Dispatch> list;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i) {
        const char *name, *bytes;
        PyObject *groups, *threads;
        Py_ssize_t length;
        Dispatch d;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq, i), "sOOy#|in", &name, &groups, &threads, &bytes, &length, &d.indirect, &d.offset) ||
            !parse_size(groups, &d.groups) || !parse_size(threads, &d.threads)) { Py_DECREF(seq); return nullptr; }
        if (d.indirect != -1 && (d.indirect < 0 || d.indirect >= (int)c->buffers.count || d.offset < 0 ||
            d.offset % 4 || size_t(d.offset) + 12 > c->buffers[d.indirect].length)) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "invalid indirect dispatch buffer or offset");
            return nullptr;
        }
        d.pipeline = c->pipelines[[NSString stringWithUTF8String:name]];
        if (!d.pipeline) { Py_DECREF(seq); PyErr_Format(PyExc_KeyError, "unknown kernel %s", name); return nullptr; }
        if (d.threads.width * d.threads.height * d.threads.depth > d.pipeline.maxTotalThreadsPerThreadgroup) {
            Py_DECREF(seq);
            PyErr_Format(PyExc_ValueError, "%s: threadgroup exceeds %zu threads", name,
                         (size_t)d.pipeline.maxTotalThreadsPerThreadgroup);
            return nullptr;
        }
        if (length < 1 || length > 4096) { Py_DECREF(seq); PyErr_SetString(PyExc_ValueError, "constants must be 1..4096 bytes"); return nullptr; }
        d.constants.assign((const uint8_t *)bytes, (const uint8_t *)bytes + length);
        list.push_back(d);
    }
    Py_DECREF(seq);
    c->programs.push_back(list);
    return PyLong_FromSsize_t((Py_ssize_t)c->programs.size() - 1);
}

static PyObject *finish(id<MTLCommandBuffer> command) {
    if (command.status == MTLCommandBufferStatusError) return failure(command.error.localizedDescription);
    return PyFloat_FromDouble((command.GPUEndTime - command.GPUStartTime) * 1e3);
}

static int parse_ids(Context *c, PyObject *ids, std::vector<size_t> &order) {
    PyObject *seq = PySequence_Fast(ids, "expected a sequence of program ids");
    if (!seq) return 0;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i) {
        Py_ssize_t k = PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(seq, i));
        if (k < 0 || k >= (Py_ssize_t)c->programs.size()) { Py_DECREF(seq); PyErr_SetString(PyExc_IndexError, "program id"); return 0; }
        order.push_back((size_t)k);
    }
    Py_DECREF(seq);
    return 1;
}

static id<MTLCommandBuffer> encode(Context *c, const std::vector<size_t> &order,
                                   const brazen_dlpack::Controls &controls, size_t resetRows) {
    id<MTLCommandBuffer> command = [c->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
    if (!command || !enc) return nil;
    if (controls.buffer) {
        id<MTLComputePipelineState> pipeline = c->pipelines[resetRows ? @"rs_mlx_reset" : @"rs_mlx_controls"];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:controls.buffer offset:0 atIndex:0];
        if (resetRows) {
            for (NSUInteger i : {17u, 18u, 20u, 28u, 29u}) [enc setBuffer:c->buffers[i] offset:0 atIndex:i];
        }
        [enc setBuffer:c->buffers[27] offset:0 atIndex:27];
        uint64_t layout[] = {controls.offset / sizeof(float), c->buffers[27].length / sizeof(float)};
        [enc setBytes:layout length:sizeof(layout) atIndex:CONSTANTS_INDEX];
        NSUInteger threads = MIN(controls.count, 128);
        if (resetRows) [enc dispatchThreadgroups:MTLSizeMake(resetRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else [enc dispatchThreads:MTLSizeMake(controls.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    for (NSUInteger i = 0; i < c->buffers.count; ++i) [enc setBuffer:c->buffers[i] offset:0 atIndex:i];
    for (size_t k : order)
        for (const Dispatch &d : c->programs[k]) {
            [enc setComputePipelineState:d.pipeline];
            [enc setBytes:d.constants.data() length:d.constants.size() atIndex:CONSTANTS_INDEX];
            if (d.indirect >= 0)
                [enc dispatchThreadgroupsWithIndirectBuffer:c->buffers[d.indirect] indirectBufferOffset:d.offset
                                     threadsPerThreadgroup:d.threads];
            else [enc dispatchThreadgroups:d.groups threadsPerThreadgroup:d.threads];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    [enc endEncoding];
    return command;
}

/* run(ctx, [program ids]) -> GPU milliseconds of the one command buffer, after waiting for it. */
static PyObject *run(PyObject *, PyObject *args) {
    PyObject *capsule, *ids, *ctrl = nullptr;
    Py_ssize_t rows = 0, cols = 0;
    int reset = 0;
    if (!PyArg_ParseTuple(args, "OO|Onnp", &capsule, &ids, &ctrl, &rows, &cols, &reset)) return nullptr;
    Context *c = owner(capsule);
    if (!c) return nullptr;
    std::vector<size_t> order;
    if (!parse_ids(c, ids, order)) return nullptr;
    brazen_dlpack::Controls controls;
    if (ctrl) {
        if (!c->pipelines[reset ? @"rs_mlx_reset" : @"rs_mlx_controls"] || c->buffers.count <= 29) {
            PyErr_SetString(PyExc_ValueError, "control import requires a rigid-body Metal program");
            return nullptr;
        }
        if (!brazen_dlpack::controls(ctrl, c->device, rows, cols, controls)) return nullptr;
        if (reset && (controls.count - rows != c->buffers[27].length / sizeof(float) ||
                      size_t(rows) != c->buffers[18].length / sizeof(uint32_t) - 12))
            return failure(@"reset input must match the simulation batch and state stride");
        if (controls.buffer == c->buffers[27] || controls.count > UINT32_MAX) {
            PyErr_SetString(PyExc_ValueError, "Metal controls must use separate storage and fit a 32-bit grid");
            return nullptr;
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> command = encode(c, order, controls, reset ? rows : 0);
        if (!command) return failure(@"cannot create a Metal command encoder");
        [command commit];
        Py_BEGIN_ALLOW_THREADS
        [command waitUntilCompleted];
        Py_END_ALLOW_THREADS
        return finish(command);
    }
}

static PyMethodDef methods[] = {
    {"create", create, METH_VARARGS, "Compile a Metal library and allocate shared buffers (sizes in bytes)."},
    {"resize_work", resize_work, METH_VARARGS, "Grow the collision work and temporary buffers."},
    {"view", view, METH_VARARGS, "Zero-copy 1-D NumPy view of a shared buffer ('f', 'i' or 'u')."},
    {"dlpack_view", dlpack_view, METH_VARARGS, "Export a shared float32 Metal buffer as a DLPack view."},
    {"program", program, METH_VARARGS, "Record a dispatch list natively; returns its id."},
    {"run", run, METH_VARARGS, "Encode programs into one command buffer, run it and return its GPU ms."},
    {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_metal", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__metal(void) { import_array(); return PyModule_Create(&module); }
