#!/bin/bash
# mkimage.sh : turn the welsi-pcie-guest docker image into a bootable guest.
#
# Runs as root INSIDE a welsi-pcie-qemu container (pcie/Makefile, target `guest`), with the
# exported guest filesystem as a tar stream on stdin:
#   docker export <container of welsi-pcie-guest> | docker run -i ... mkimage.sh OUT UID GID
# Writes OUT/Image (uncompressed kernel), OUT/rootfs.img (ext4), OUT/kver and hands them to
# UID:GID. Root is needed only so the extracted files keep their owners and modes.
set -euo pipefail
OUT=$1 OWNER=$2:$3
HERE=$(cd "$(dirname "$0")" && pwd)
R=/build/rootfs

[ -d "$OUT" ] || { echo "mkimage.sh: $OUT does not exist" >&2; exit 1; }
trap 'rm -f "$OUT/Image.tmp" "$OUT/rootfs.img.tmp"' EXIT
mkdir -p "$R"
tar -x -p --numeric-owner -C "$R" -f -
rm -f "$R/.dockerenv"

KVER=$(cat "$R/etc/welsi-kver")
install -m 0755 "$HERE/init" "$R/sbin/welsi-init"
mkdir -p "$R/work" "$R/data" "$R/ctl"
echo welsi-guest > "$R/etc/hostname"
printf '127.0.0.1 localhost\n127.0.1.1 welsi-guest\n' > "$R/etc/hosts"
: > "$R/etc/fstab"
# depmod for the module tree (the guest has no initramfs; 9p etc. load with modprobe)
depmod -b "$R" "$KVER"

# kernel: Ubuntu's arm64 vmlinuz is a gzip'd Image; boot the plain Image
if gzip -t "$R/boot/vmlinuz-$KVER" 2>/dev/null; then
	gzip -dc "$R/boot/vmlinuz-$KVER" > "$OUT/Image.tmp"
else
	cp "$R/boot/vmlinuz-$KVER" "$OUT/Image.tmp"
fi
mv "$OUT/Image.tmp" "$OUT/Image"
cp "$R/boot/config-$KVER" "$OUT/config"
echo "$KVER" > "$OUT/kver"

# ext4 image: content + 2 GiB of free space for the (snapshot) writable root
USED_MB=$(du -sm "$R" | cut -f1)
SIZE_MB=$(( USED_MB + 2048 ))
rm -f "$OUT/rootfs.img.tmp"
mke2fs -q -t ext4 -L welsi-root -E root_owner=0:0 -d "$R" "$OUT/rootfs.img.tmp" "${SIZE_MB}M"
mv "$OUT/rootfs.img.tmp" "$OUT/rootfs.img"
chown "$OWNER" "$OUT/Image" "$OUT/config" "$OUT/kver" "$OUT/rootfs.img"
echo "guest: kernel $KVER, rootfs ${USED_MB} MiB used of ${SIZE_MB} MiB"
