# Reports and poster

- [Final report](ECE284_Team_We-L-S-I_Report.pdf) and its [LaTeX source](report.tex)
- [Poster](ECE284_Team_We-L-S-I_Poster.pdf)
- [Progress report](ECE284_Team_We-L-S-I_Progress_Report.pdf) and its [Word source](../docs/ECE284_Progress_Report.docx)
- [FPGA report](ECE284_Team_We-L-S-I_FPGA_Report.pdf) and its [LaTeX source](fpga_report.tex)

The final report covers the core, trained model, differential video and the seven poster alphas. The FPGA report uses the plain 16-bit combined `corelet` and its archived Quartus results. [Quartus reports](../hardware/fpga/reports/pe-fused/fused0-default-corelet-seed1/). A fresh build of the submission RTL reproduced every summary: [recheck](../hardware/fpga/reports/submission-recheck/).

The progress report PDF preserves the Word document text and tables in a Pandoc conversion. Its page layout differs from the Word source.

Build both reports from this directory. The final report uses the bundled `IEEEtran.cls` through the link in this directory.

```sh
latexmk -pdf report.tex fpga_report.tex
```
