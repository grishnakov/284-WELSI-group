# Part 1 software

Open the [notebook](VGG16_Quantization_Aware_Training.ipynb) or its [PDF export](VGG16_Quantization_Aware_Training.pdf). Use a Python kernel with NumPy for the stored vector checks. To rerun checkpoint inference, install the [software environment](../../software/) and place `vgg16_sq_4b.pt` in `software/final/` at the repository root.

The [training recipe](../../software/reproduce.sh) records the teacher, full-precision student, and quantization-aware training stages. The [verification code](../../software/qvgg/recover_psum.py) generates the arrays consumed by the [vector exporter](../../tools/gen_vectors.py).
