# Remaining work before submission

## Model artifacts

- [ ] Recover `software/final/vgg16_sq_4b.pt` and `software/final/vgg16_sq_c16_4b.pt` from the team or regenerate them. Verify their SHA-256 hashes against the [8-channel export](hardware/model_export/scales.json) and [16-channel export](hardware/model_export_c16/scales.json). If including the checkpoints, verify that the submission commit contains them despite the root `*.pt` ignore rule.
- [ ] With the 8-channel checkpoint and CIFAR-10 available, rerun the [Part 1 notebook](Part1_Vanilla/software/VGG16_Quantization_Aware_Training.ipynb) through the live `print(model)`, full-test accuracy, and 1,000-image recovery cells. Re-export the PDF. The current notebook executes the committed one-image export check and shows the archived full-model metrics.
- [ ] Rerun the checkpoint-dependent [16-channel evaluation](software/final/RESULTS_C16.md) and [full VGG16 single-core replay](Part3_Alphas/alpha5/) if refreshed model evidence is needed. The packaged RTL examples run with the committed vectors.

## Grading and submission

- [ ] In the course environment, run `iveri filelist` and `irun` in each `sim/` directory. Verify the Part 1 course-supplied replacement files with the actual grading environment. The testbench accepts the documented three-header-token binary vector layout. Part 1 uses the selected combined core in WS mode, with the OS IFIFO disclosed. Part 2 compiled with stock Icarus. The full run exceeded the eight-minute local time limit in Icarus and passed in Verilator with 2,049 checks per schedule.
- [ ] Confirm the archived plain-corelet Quartus fit maps the exact submission RTL and settings. If a fresh match is needed, rerun Quartus 19.1 and update both PDFs from the same fit, STA, and power reports. See the [working FPGA flow](hardware/fpga/README.md).
- [ ] Confirm the poster-day commit for `initial` and review the final report for any implementation work added after the poster. The report records the fused PE option and the submission packaging changes.
- [ ] Commit the standalone submission files to the team's repository.
- [ ] Verify staff repository access and verify the `final` tag on GitHub by December 12, 2026 at 11:59 p.m. Pacific. Check existing tags before creating them.
