# pcie/Makefile : build and test the simulated WELSI PCIe device stack.
#
#   make -C pcie images   docker images: welsi-pcie-qemu, welsi-pcie-guest (+ welsi-pcie-sim)
#   make -C pcie sim      device model: make -C pcie/sim lib       -> build/sim/
#   make -C pcie server   welsi-vfu (stub + real when build/sim has the library) -> build/server/
#   make -C pcie driver   welsi.ko + welsi-run for the guest kernel  -> build/driver/
#   make -C pcie guest    guest kernel + ext4 root filesystem       -> build/guest/
#   make -C pcie wheel    make -C pcie/python wheel (if it has a Makefile)
#   make -C pcie all      all of the above except images
#   make -C pcie smoke    end-to-end test in the guest (pcie/scripts/smoke)
#
# Every build step runs in a container as the calling user; outputs go to pcie/build/.
PCIE        := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT        := $(abspath $(PCIE)/..)
B           := $(PCIE)/build
QEMU_IMAGE  ?= welsi-pcie-qemu
GUEST_IMAGE ?= welsi-pcie-guest
SIM_IMAGE   ?= welsi-pcie-sim
UIDGID      := $(shell id -u):$(shell id -g)
DOCKER_RUN   = docker run --rm --user $(UIDGID) -e HOME=/tmp -v $(ROOT):$(ROOT) -w $(ROOT)
SIM_DF      := $(wildcard $(PCIE)/docker/sim.Dockerfile)

all: sim server driver guest wheel

images:
	docker build -f $(PCIE)/docker/qemu.Dockerfile --target guest -t $(GUEST_IMAGE) $(PCIE)/docker
	docker build -f $(PCIE)/docker/qemu.Dockerfile -t $(QEMU_IMAGE) $(PCIE)/docker
ifneq ($(SIM_DF),)
	docker build -f $(SIM_DF) -t $(SIM_IMAGE) $(PCIE)/docker
endif

# pcie/sim's Makefile runs itself in the welsi-pcie-sim image when needed
sim:
	@if [ -f $(PCIE)/sim/Makefile ]; then $(MAKE) -C $(PCIE)/sim lib; \
	else echo "pcie/sim has no Makefile yet: skipping (the server builds with the stub)"; fi

server:
	$(DOCKER_RUN) $(QEMU_IMAGE) make -C pcie/server $(if $(WELSI_DEV),WELSI_DEV=$(WELSI_DEV))

driver:
	$(DOCKER_RUN) $(QEMU_IMAGE) make -C pcie/driver

guest: $(B)/guest/rootfs.img

# rebuild the guest when the docker image, init or mkimage.sh change
$(B)/guest/.image-id: FORCE
	@mkdir -p $(B)/guest
	@id=$$(docker image inspect -f '{{.Id}}' $(GUEST_IMAGE)) || { echo "no $(GUEST_IMAGE) image: make -C pcie images" >&2; exit 1; }; \
	[ "$$(cat $@ 2>/dev/null)" = "$$id" ] || echo "$$id" > $@

$(B)/guest/rootfs.img: $(B)/guest/.image-id $(PCIE)/guest/init $(PCIE)/guest/mkimage.sh
	@cid=$$(docker create $(GUEST_IMAGE) true) && \
	docker export $$cid | docker run --rm -i -v $(ROOT):$(ROOT):ro -v $(B)/guest:$(B)/guest \
		$(QEMU_IMAGE) bash $(PCIE)/guest/mkimage.sh $(B)/guest $(shell id -u) $(shell id -g); \
	rc=$$?; docker rm $$cid >/dev/null; \
	exit $$rc

wheel:
	@if [ -f $(PCIE)/python/Makefile ]; then $(MAKE) -C $(PCIE)/python wheel; \
	else echo "pcie/python has no Makefile yet: skipping"; fi

smoke: server driver guest
	$(PCIE)/scripts/smoke

clean:
	rm -rf $(B)/server $(B)/driver $(B)/guest

FORCE:
.PHONY: all images sim server driver guest wheel smoke clean FORCE
