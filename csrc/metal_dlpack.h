// Copyright 2026 Sunderlabs UG. Licensed under Apache-2.0.
// Legacy DLPack ABI (https://dmlc.github.io/dlpack/latest/c_api.html), restricted
// to float32 Metal tensors. data is the retained MTLBuffer, not its CPU address.
#pragma once

#include <cstdint>
#include <new>

namespace brazen_dlpack {

constexpr int32_t metal = 8;
constexpr uint8_t float_code = 2;

struct Device { int32_t type, id; };
struct DType { uint8_t code, bits; uint16_t lanes; };
struct Tensor {
    void *data;
    Device device;
    int32_t ndim;
    DType dtype;
    int64_t *shape, *strides;
    uint64_t byte_offset;
};
struct Managed {
    Tensor tensor;
    void *manager_ctx;
    void (*deleter)(Managed *);
};
struct View {
    View(id<MTLBuffer> backing, int64_t rows, int64_t cols, int64_t stride, uint64_t offset)
        : buffer(backing), shape{rows, cols}, strides{stride, 1},
          managed{{(__bridge void *)backing, {metal, 0}, 2, {float_code, 32, 1},
                   shape, strides, offset}, this, release} {}

    static void release(Managed *m) { delete static_cast<View *>(m->manager_ctx); }

    id<MTLBuffer> buffer;
    int64_t shape[2], strides[2];
    Managed managed;
};

inline void free_capsule(PyObject *capsule) {
    if (!PyCapsule_IsValid(capsule, "dltensor")) return; // consumed capsules own nothing
    auto *m = static_cast<Managed *>(PyCapsule_GetPointer(capsule, "dltensor"));
    m->deleter(m);
}

inline PyObject *view(id<MTLBuffer> buffer, Py_ssize_t rows, Py_ssize_t cols,
                      Py_ssize_t stride, Py_ssize_t offset) {
    const size_t elements = buffer.length / sizeof(float);
    if (rows < 1 || cols < 1 || stride < cols || offset < 0 ||
        size_t(offset) > elements || size_t(cols) > elements - size_t(offset) ||
        size_t(rows - 1) > (elements - size_t(offset) - size_t(cols)) / size_t(stride)) {
        PyErr_SetString(PyExc_ValueError, "Metal tensor view exceeds its buffer");
        return nullptr;
    }
    auto *v = new (std::nothrow) View(buffer, rows, cols, stride, size_t(offset) * sizeof(float));
    if (!v) return PyErr_NoMemory();
    PyObject *capsule = PyCapsule_New(&v->managed, "dltensor", free_capsule);
    if (!capsule) delete v;
    return capsule;
}

struct Controls {
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0, count = 0;
};

inline bool controls(PyObject *capsule, id<MTLDevice> device, Py_ssize_t rows,
                     Py_ssize_t cols, Controls &out) {
    auto *m = static_cast<Managed *>(PyCapsule_GetPointer(capsule, "dltensor"));
    if (!m) return false;
    const Tensor &t = m->tensor;
    if (rows < 1 || cols < 1 || !t.data ||
        t.device.type != metal || t.device.id != 0 ||
        t.ndim != 2 || !t.shape || t.shape[0] != rows || t.shape[1] != cols ||
        t.dtype.code != float_code || t.dtype.bits != 32 || t.dtype.lanes != 1 ||
        (t.strides && ((rows > 1 && t.strides[0] != cols) || (cols > 1 && t.strides[1] != 1))) ||
        t.byte_offset % sizeof(float) != 0) {
        PyErr_SetString(PyExc_ValueError, "expected row-contiguous float32 Metal controls of shape (n_env, nu)");
        return false;
    }
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)t.data;
    const size_t bytes = buffer.length;
    if (buffer.device != device || t.byte_offset > bytes ||
        size_t(rows) > (bytes - t.byte_offset) / sizeof(float) / size_t(cols)) {
        PyErr_SetString(PyExc_ValueError, "Metal controls exceed their buffer or are on a different device");
        return false;
    }
    out = {buffer, t.byte_offset, size_t(rows) * size_t(cols)};
    return true;
}

} // namespace brazen_dlpack
