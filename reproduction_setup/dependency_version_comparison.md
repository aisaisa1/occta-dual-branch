# Full original-snapshot / installed-version comparison

Generated from environment.lock.yml and the actual manager package manifest. Every primary environment.yml requirement is installed.

| Package | Original snapshot | Selected | Reason / impact |
|---|---|---|---|
| _libavif_api | not recorded | 1.4.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| anyio | 4.8.0 | 4.12.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| aom | not recorded | 3.14.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| attrs | 25.1.0 | 26.1.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| beautifulsoup4 | 4.12.3 | 4.15.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| ca-certificates | 2024.12.31 | 2026.7.22 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| cairo | not recorded | 1.18.6 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| certifi | 2024.12.14 | 2022.12.7 | Transitive version resolved under official primary pins; imports/pip check passed. |
| charset-normalizer | 3.4.1 | 2.1.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| click | 8.0.3 | 8.1.8 | Transitive version resolved under official primary pins; imports/pip check passed. |
| cloudpickle | 2.0.0 | 3.1.2 | Transitive version resolved under official primary pins; imports/pip check passed. |
| colorama | 0.4.5 | 0.4.6 | Transitive version resolved under official primary pins; imports/pip check passed. |
| cycler | not recorded | 0.12.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| exceptiongroup | 1.2.2 | 1.3.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| ffmpy | 0.5.0 | 1.0.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| fftw | not recorded | 3.3.11 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| font-ttf-dejavu-sans-mono | not recorded | 2.37 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| font-ttf-inconsolata | not recorded | 3.000 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| font-ttf-source-code-pro | not recorded | 2.038 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| font-ttf-ubuntu | not recorded | 0.83 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| fontconfig | not recorded | 2.18.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| fonts-conda-ecosystem | not recorded | 1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| fonts-conda-forge | not recorded | 1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| fonttools | not recorded | 4.60.2 | Transitive version resolved under official primary pins; imports/pip check passed. |
| freeglut | not recorded | 3.2.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| fribidi | not recorded | 1.0.17 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| gdk-pixbuf | not recorded | 2.44.8 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| getopt-win32 | not recorded | 0.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| ghostscript | not recorded | 10.08.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| giflib | 5.2.1 | 6.1.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| graphite2 | not recorded | 1.3.15 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| graphviz | not recorded | 14.1.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| gts | not recorded | 0.7.6 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| h11 | 0.14.0 | 0.16.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| httpcore | 1.0.7 | 1.0.9 | Transitive version resolved under official primary pins; imports/pip check passed. |
| icu | not recorded | 78.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| idna | 2.10 | 3.4 | Transitive version resolved under official primary pins; imports/pip check passed. |
| imagemagick | not recorded | 7.1.2_31 | Unpinned in primary file and absent from snapshot; Windows Conda solve. Corruption regeneration equivalence remains unverified. |
| imath | not recorded | 3.2.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| jasper | not recorded | 4.2.9 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| jbig | not recorded | 2.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| Jinja2 | 2.11.3 | 3.1.6 | Unpinned transitive dependency in primary environment; torch-index resolver selected 3.1.6. Gradio requires <4.0, not >=3.0; no conflict with original 2.11.3 is claimed. Template utility. |
| jsonschema | 4.23.0 | 4.25.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| jsonschema-specifications | 2024.10.1 | 2025.9.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| kiwisolver | not recorded | 1.4.7 | Transitive version resolved under official primary pins; imports/pip check passed. |
| lcms2 | 2.12 | 2.19.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| lerc | not recorded | 4.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libavif16 | not recorded | 1.4.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libbrotlicommon | not recorded | 1.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libbrotlidec | not recorded | 1.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libbrotlienc | not recorded | 1.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libdav1d | not recorded | 1.5.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libdav1d7 | not recorded | 1.5.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libde265 | not recorded | 1.1.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libdeflate | not recorded | 1.25 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libexpat | not recorded | 2.8.5 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libffi | 3.3 | 3.7.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libfreetype | not recorded | 2.14.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libfreetype6 | not recorded | 2.14.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libgcc | not recorded | 16.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libgd | not recorded | 2.3.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libglib | not recorded | 2.90.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libgomp | 9.3.0 | 16.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libharfbuzz | not recorded | 14.6.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libheif | not recorded | 1.23.6 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libhwy | not recorded | 1.4.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libiconv | 1.15 | 1.18 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libintl | not recorded | 0.22.5 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libjpeg-turbo | not recorded | 3.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libjxl | not recorded | 0.12.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| liblzma | not recorded | 5.8.3 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libpng | 1.6.37 | 1.6.59 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libraw | not recorded | 0.22.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| librsvg | not recorded | 2.62.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libsqlite | not recorded | 3.53.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libtiff | 4.2.0 | 4.7.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libwebp-base | 1.2.0 | 1.6.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libwinpthread | not recorded | 12.0.0.r4.gg4f2fc60ca | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libxcb | not recorded | 1.17.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libxml2 | not recorded | 2.15.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libxml2-16 | not recorded | 2.15.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libzip | not recorded | 1.11.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| libzlib | not recorded | 1.3.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| MarkupSafe | 2.0.1 | 2.1.5 | 2.1.5 satisfies selected Jinja2 and Gradio ~=2.0; template utility. |
| narwhals | 1.24.0 | 2.21.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| openexr | not recorded | 3.5.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| openjpeg | not recorded | 2.5.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| openjph | not recorded | 0.32.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| openssl | 1.1.1w | 3.6.5 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| orjson | 3.10.15 | 3.11.5 | Transitive version resolved under official primary pins; imports/pip check passed. |
| packaging | 21.0 | 26.3 | Transitive version resolved under official primary pins; imports/pip check passed. |
| pango | not recorded | 1.58.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| pcre2 | not recorded | 10.47 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| pip | 21.2.4 | 24.3.1 | Explicit Python-3.9-compatible installation tooling, not an experiment dependency. |
| pixman | not recorded | 0.46.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| portalocker | 2.3.2 | 3.2.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| pthread-stubs | not recorded | 0.4 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| pyparsing | 3.2.0 | 3.3.3 | Transitive version resolved under official primary pins; imports/pip check passed. |
| python | 3.9.7 | 3.9.23 | 3.9 minor retained; newer available patch selected by primary python=3.9. Platform/math-library differences preclude bitwise equivalence claims. |
| pytz | 2021.3 | 2026.5 | Transitive version resolved under official primary pins; imports/pip check passed. |
| pywin32 | not recorded | 312 | Transitive version resolved under official primary pins; imports/pip check passed. |
| rav1e | not recorded | 0.8.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| regex | 2024.11.6 | 2026.1.15 | Transitive version resolved under official primary pins; imports/pip check passed. |
| rpds-py | 0.22.3 | 0.27.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| setuptools | 58.0.4 | 75.8.0 | Explicit Python-3.9-compatible installation tooling, not an experiment dependency. |
| six | 1.16.0 | 1.17.0 | Transitive version resolved under official primary pins; imports/pip check passed. |
| soupsieve | 2.6 | 2.8.4 | Transitive version resolved under official primary pins; imports/pip check passed. |
| svt-av1 | not recorded | 4.2.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| tk | 8.6.11 | 8.6.13 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| torch | 2.0.1 | 2.0.1+cu117 | Same upstream version; explicitly selected matching official CUDA 11.7 Windows wheel. Numerical core version retained. |
| torchvision | 0.15.2 | 0.15.2+cu117 | Same upstream version; explicitly selected matching official CUDA 11.7 Windows wheel. Numerical core version retained. |
| tzdata | 2025.2 | 2026c | Windows/platform binary dependency resolution; outside pinned scientific core. |
| ucrt | not recorded | 10.0.26100.0 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| urllib3 | 1.25.11 | 1.26.13 | Transitive version resolved under official primary pins; imports/pip check passed. |
| vc | not recorded | 14.5 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| vc14_runtime | not recorded | 14.51.36247 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| vcomp14 | not recorded | 14.51.36247 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| vs2015_runtime | not recorded | 14.51.36247 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| wand | not recorded | 0.6.10 | Unpinned in primary file and absent from snapshot; Windows Conda solve. Corruption regeneration equivalence remains unverified. |
| wheel | 0.37.0 | 0.45.1 | Explicit Python-3.9-compatible installation tooling, not an experiment dependency. |
| x265 | not recorded | 3.5 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libice | not recorded | 1.1.2 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libsm | not recorded | 1.2.6 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libx11 | not recorded | 1.8.13 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libxau | not recorded | 1.0.12 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libxdmcp | not recorded | 1.1.5 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libxext | not recorded | 1.3.7 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libxpm | not recorded | 3.5.19 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| xorg-libxt | not recorded | 1.3.1 | Windows/platform binary dependency resolution; outside pinned scientific core. |
| zipp | 3.21.0 | 3.23.1 | Transitive version resolved under official primary pins; imports/pip check passed. |
| zstd | 1.4.9 | 1.5.7 | Windows/platform binary dependency resolution; outside pinned scientific core. |

## Snapshot-only packages not selected

The recommended primary file is the installation source. The snapshot additionally contains historical Linux runtime packages, both cu11/cu12 NVIDIA bundles, Triton, notebook/dev/monitoring utilities, and other unused packages. These are not failed installations. Windows torch ships its own CUDA DLLs. No Git dependency is declared in either official environment file.

`-libgcc-mutex`, `appdirs`, `asttokens`, `attr`, `attrdict`, `backcall`, `black`, `blas`, `chardet`, `cmake`, `comm`, `debugpy`, `decorator`, `entrypoints`, `executing`, `flake8`, `freetype`, `gmp`, `gnutls`, `hf-transfer`, `importlib-metadata`, `intel-openmp`, `ipykernel`, `ipython`, `isort`, `jedi`, `jpeg`, `jupyter-client`, `jupyter-core`, `lame`, `latex2mathml`, `ld-impl-linux-64`, `libblas`, `libcblas`, `libgcc-ng`, `libidn2`, `liblapack`, `libsodium`, `libstdcxx-ng`, `libtasn1`, `libunistring`, `libuv`, `libwebp`, `lit`, `lz4-c`, `markdown`, `matplotlib-inline`, `mccabe`, `mdtex2html`, `mkl`, `mkl-fft`, `mkl-random`, `mkl-service`, `ncurses`, `nest-asyncio`, `nettle`, `nvidia-cublas-cu11`, `nvidia-cublas-cu12`, `nvidia-cuda-cupti-cu11`, `nvidia-cuda-cupti-cu12`, `nvidia-cuda-nvrtc-cu11`, `nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu11`, `nvidia-cuda-runtime-cu12`, `nvidia-cudnn-cu11`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu11`, `nvidia-cufft-cu12`, `nvidia-curand-cu11`, `nvidia-curand-cu12`, `nvidia-cusolver-cu11`, `nvidia-cusolver-cu12`, `nvidia-cusparse-cu11`, `nvidia-cusparse-cu12`, `nvidia-ml-py`, `nvidia-nccl-cu11`, `nvidia-nccl-cu12`, `nvidia-nvjitlink-cu12`, `nvidia-nvtx-cu11`, `nvidia-nvtx-cu12`, `nvitop`, `olefile`, `openh264`, `parameterized`, `parso`, `pexpect`, `pickleshare`, `platformdirs`, `prompt-toolkit`, `psutil`, `ptyprocess`, `pure-eval`, `pycodestyle`, `pyflakes`, `pygments`, `pypinyin`, `python-abi`, `pyzmq`, `readline`, `seaborn`, `simplejson`, `sniffio`, `sqlite`, `stack-data`, `tiktoken`, `toml`, `torchsummary`, `tornado`, `traitlets`, `triton`, `wcwidth`, `xz`, `yattag`, `zeromq`, `zlib`
