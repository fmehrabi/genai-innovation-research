# Reproducibility Code Note

The Python files in this folder are frozen reference copies of the scripts
executed during Phase 3.

IMPORTANT:
Several scripts resolve inputs relative to their original stage directory.
Therefore these flat copies should NOT be executed directly from this folder
unless their paths are adapted.

Authoritative executable locations remain the original stage folders:
02_Data_Audit
03_Grouped_Split
04_Model_Training
05_Interpretation
06_External_Validation_Design
07_External_Vensim_Validation
08_Final_Synthesis

The public GitHub package should preserve the stage hierarchy (or refactor
the scripts to accept an explicit project-root argument) before claiming a
one-command reproduction workflow.
