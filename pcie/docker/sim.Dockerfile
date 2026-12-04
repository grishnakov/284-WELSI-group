# welsi-pcie-sim : build environment for pcie/sim (Verilator model of the WELSI device).
#
#   docker build -t welsi-pcie-sim -f pcie/docker/sim.Dockerfile pcie/docker
#   docker run --rm --user $(id -u):$(id -g) -v $PWD:$PWD -w $PWD welsi-pcie-sim make -C pcie/sim lib
#
# Ubuntu 24.04 so that the libraries built here (libwelsidev.so: libstdc++ and libc only)
# load on a plain Ubuntu 24.04 host and in the other pcie containers. Verilator is apt's
# 5.020, which builds and runs the device top without problems (pcie/sim/README.md).
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      verilator g++ make perl python3 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Containers run as the host user (--user uid:gid), which has no home in the image.
ENV HOME=/tmp
