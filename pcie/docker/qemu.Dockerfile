# qemu.Dockerfile : QEMU + vfio-user server toolchain, and the guest root filesystem.
#
# Two images come out of this file (see pcie/Makefile, target `images`):
#
#   docker build -f pcie/docker/qemu.Dockerfile --target guest -t welsi-pcie-guest pcie/docker
#       Ubuntu 24.04 aarch64 user space + kernel for the QEMU guest (Python 3.12, numpy,
#       CPU-only PyTorch, pciutils). Exported to an ext4 image by `make -C pcie guest`.
#
#   docker build -f pcie/docker/qemu.Dockerfile -t welsi-pcie-qemu pcie/docker
#       The host-side runtime: QEMU (aarch64-softmmu, KVM, virtfs, slirp, vfio-user client),
#       libvfio-user, verilator + g++ (pcie/sim builds here too), and the headers of the
#       guest kernel so the driver module can be built against it.
#
# Pinned versions (change here and in pcie/guest/README.md together).
ARG QEMU_VERSION=11.1.3
ARG LIBVFIO_USER_COMMIT=196eb1787f59c0be810198b7cee20c1484c8fc68
ARG TORCH_VERSION=2.14.1
ARG TORCHVISION_VERSION=0.29.1

# ---------------------------------------------------------------------------------------
# Guest root filesystem
# ---------------------------------------------------------------------------------------
FROM ubuntu:24.04 AS guest
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ENV DEBIAN_FRONTEND=noninteractive
# linux-image-virtual = the -generic kernel and its base modules (virtio, 9p, ext4).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      linux-image-virtual kmod pciutils iproute2 procps util-linux less file \
      python3 python3-pip python3-venv ca-certificates strace \
 && ls /boot/vmlinuz-* | sed 's|.*/vmlinuz-||' > /etc/welsi-kver \
 && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir --break-system-packages \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} numpy \
 && python3 -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"

# ---------------------------------------------------------------------------------------
# QEMU and libvfio-user, built from source
# ---------------------------------------------------------------------------------------
FROM ubuntu:24.04 AS build
ARG QEMU_VERSION
ARG LIBVFIO_USER_COMMIT
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential pkg-config ninja-build meson git curl ca-certificates xz-utils \
      python3 python3-venv flex bison \
      libglib2.0-dev libpixman-1-dev zlib1g-dev libfdt-dev libslirp-dev \
      libcap-ng-dev libattr1-dev libjson-c-dev libcmocka-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN curl -fsSL https://download.qemu.org/qemu-${QEMU_VERSION}.tar.xz | tar -xJ \
 && cd qemu-${QEMU_VERSION} \
 && ./configure --prefix=/usr/local --target-list=aarch64-softmmu \
      --enable-kvm --enable-virtfs --enable-slirp --enable-fdt=system \
      --disable-docs --disable-gtk --disable-sdl --disable-vnc --disable-opengl \
      --disable-werror \
 && make -j"$(nproc)" \
 && make install \
 && cd .. && rm -rf qemu-${QEMU_VERSION}
RUN git clone https://github.com/nutanix/libvfio-user.git \
 && cd libvfio-user && git checkout ${LIBVFIO_USER_COMMIT} \
 && meson setup build --buildtype=release --prefix=/usr/local --libdir=lib \
 && ninja -C build && ninja -C build install \
 && git rev-parse HEAD > /usr/local/share/libvfio-user.commit

# ---------------------------------------------------------------------------------------
# Runtime + build tools (default target): welsi-pcie-qemu
# ---------------------------------------------------------------------------------------
FROM ubuntu:24.04
ARG QEMU_VERSION
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=guest /etc/welsi-kver /etc/welsi-kver
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential pkg-config make git ca-certificates python3 \
      verilator \
      libglib2.0-0t64 libpixman-1-0 zlib1g libfdt1 libslirp0 libcap-ng0 libattr1 \
      libjson-c5 libjson-c-dev \
      linux-headers-$(cat /etc/welsi-kver) kmod e2fsprogs \
      procps iproute2 file xxd \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local /usr/local
RUN ldconfig && qemu-system-aarch64 --version && echo ${QEMU_VERSION} > /usr/local/share/qemu.version
