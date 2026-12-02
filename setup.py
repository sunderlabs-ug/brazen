"""Builds the Metal host extension brazen._metal (Objective-C++, macOS only)."""
import platform
import sys

import numpy as np
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

if sys.platform != 'darwin' or platform.machine() != 'arm64':
    raise RuntimeError('brazen needs Apple silicon')
if int(platform.mac_ver()[0].split('.')[0]) < 15:
    raise RuntimeError('brazen needs macOS 15 or later for Metal math mode')


class MetalBuildExt(build_ext):
    def build_extensions(self):
        if '.mm' not in self.compiler.src_extensions:
            self.compiler.src_extensions.append('.mm')
        super().build_extensions()


setup(
    ext_modules=[Extension(
        'brazen._metal', sources=['csrc/metal_host.mm'], depends=['csrc/metal_dlpack.h'],
        include_dirs=[np.get_include()], language='c++',
        extra_compile_args=['-O3', '-std=c++17', '-fobjc-arc'],
        extra_link_args=['-framework', 'Metal', '-framework', 'Foundation'])],
    cmdclass={'build_ext': MetalBuildExt},
)
