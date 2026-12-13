# spes-build

CI build repo for ArrowOS 13 (arrow-13.1) for Redmi Note 11 (`spes`).

Workflows live in `.github/workflows/` and run on Incredibuild hosted runners.
Builds are started manually via **Actions → Build ArrowOS 13 (spes) → Run workflow**;
the ROM zip is uploaded as a workflow artifact.

Source trees used by the build:

- Manifest: `ArrowOS/android_manifest` branch `arrow-13.1`
- Device: `kuroyam1/device_xiaomi_spes` branch `13.0` → `device/xiaomi/spes`
- Vendor: `kuroyam1/vendor_xiaomi_spes` branch `13.0` → `vendor/xiaomi/spes` (cloned by device `vendorsetup.sh`)
- Kernel: `kuroyam1/kernel_xiaomi_spes` branch `main` → `kernel/xiaomi/spes` (cloned by device `vendorsetup.sh`)
