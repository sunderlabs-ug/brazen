"""Machine-readable diagnostics for Brazen callers."""


class BrazenError(RuntimeError):
    """A failed operation and the specific change needed to retry it."""

    def __init__(self, code, path, message, fix, estimate=None):
        super().__init__(message)
        self.code, self.path, self.message = code, path, message
        self.fix, self.estimate = fix, estimate

    def to_dict(self):
        return dict(ok=False, code=self.code, path=self.path, message=self.message,
                    fix=self.fix, estimate=self.estimate)


def _smoke():
    from . import _metal as rm

    ctx = rm.create("""
        #include <metal_stdlib>
        using namespace metal;
        kernel void smoke(device uint *out [[buffer(0)]], constant uint &x [[buffer(30)]]) {
            out[0] = x * 2u + 1u;
        }
    """, [4])
    program = rm.program(ctx, [('smoke', (1, 1, 1), (1, 1, 1), (20).to_bytes(4, 'little'))])
    ms = rm.run(ctx, [program])
    value = int(rm.view(ctx, 0, 'u')[0])
    if value != 41:
        raise RuntimeError(f'Metal smoke kernel returned {value}, expected 41')
    return dict(ok=True, result=value, gpu_ms=ms)


def doctor():
    """Check the supported runtime and verify an actual shared-buffer Metal dispatch."""
    import platform

    os_version = platform.mac_ver()[0]
    arch = platform.machine()
    errors = []
    if platform.system() != 'Darwin' or not os_version or int(os_version.split('.')[0]) < 15:
        errors.append(BrazenError('unsupported_os', 'macos', 'Brazen requires macOS 15 or newer.',
                                  'Use an Apple silicon Mac running macOS 15 or newer.'))
    if arch != 'arm64':
        errors.append(BrazenError('unsupported_arch', 'architecture', f'Python is running on {arch}.',
                                  'Run an arm64 Python interpreter on Apple silicon.'))
    metal = None
    if not errors:
        try:
            metal = _smoke()
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            errors.append(BrazenError('metal_smoke_failed', 'metal', str(exc),
                                      'Rebuild brazen._metal for this interpreter and check Metal device access.'))
    version = None
    try:
        import mujoco
        version = mujoco.__version__
        if version != '4.0.1':
            errors.append(BrazenError('unsupported_mujoco', 'mujoco', f'Found MuJoCo {version}.',
                                      'Install mujoco-core==4.0.1.'))
    except (ImportError, OSError) as exc:
        errors.append(BrazenError('missing_mujoco', 'mujoco', str(exc), 'Install mujoco-core==4.0.1.'))
    return dict(ok=not errors, macos=os_version, architecture=arch, mujoco=version, metal=metal,
                diagnostics=[e.to_dict() for e in errors])
