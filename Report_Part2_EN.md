## Part 2. The silent cluster

We joined 575,061 HDFS_v1 traces with their labels by BlockId and sampled 150,000 blocks with stratification (seed 42). Anomalies accounted for 4,392 blocks (2.93%). We observed 29 event types. Median, 95th percentile and maximum lengths were 19, 28 and 298 events. The stratified split contained 105,000 training, 22,500 validation and 22,500 test blocks with no shared IDs (Appendix A, 2.1).

Different blocks can follow the same workflow. Removing repeats would distort the workload. Of the test blocks, 21,642 repeated a full training trace and 858 were unseen. Reporting unseen results separately tests generalization to new patterns. Anomaly prevalence was 19.46% in this subset versus 2.93% overall, so AP values across subsets require care.

Balanced logistic regression used full event counts. The GRU used a training-only vocabulary, 16-dimensional embeddings and 64 hidden units (16,305 parameters). We retained the first 28 events based on the training 95th percentile. This clipped 4.14% of training blocks and can hide late failures. Packing prevents padding from updating the final state. With weighted BCE, Adam (0.001), batches of 256 and patience 2, epoch 7 had the best validation AP (0.98795). Validation F1 selected thresholds of 0.72112 for counts and 0.898123 for the GRU (Appendix A, 2.2–2.3).

**Table 2. Block-level test results. PR-AUC is average precision (AP).**

| Model | Blocks | PR-AUC | F1 | FPR |
|---|---|---:|---:|---:|
| Counts | all | 0.95080 | 0.97914 | 0.1190% |
| Counts | unseen | 0.88960 | 0.94017 | 2.7496% |
| GRU | all | 0.99190 | 0.98018 | 0.0458% |
| GRU | unseen | 0.97000 | 0.93976 | 1.3025% |

The GRU detected 643 of 659 anomalies with 10 false alarms. Shuffling full traces changed AP from 0.99190 to 0.04763 (Δ -0.94428). Shuffling only retained events kept the model input counts identical and gave AP 0.04979 (Δ -0.94212). This controlled drop shows strong order sensitivity, although random orders can be unrealistic. The count model missed only two anomalies but raised 26 false alarms. If missed failures are costly, keep the count model in the review process.


**Block review (Appendix A, 2.4)**

- blk_-1239601739653457681 (detected, score 0.999681). E7 reports a write exception after two receive starts. The trace ends without E9 receipt or E26 storage confirmation.
- blk_942542897661421876 (detected, score 0.979738). The block has three receipt confirmations, but E27 reports a redundant storage request. This extra request interrupts the E26 updates in an unseen trace.
- blk_8486131247779487439 (missed, score 0.148828). The retained prefix ends with three deletion events after invalidation. The explicit deletion error E20 occurs at position 29, beyond the 28-event limit.

### Handover numbers for Part 3

At the same workload mix, forecast AP 0.9919 and about 290 alerts per 10,000 blocks, including 4.4 false alarms. The estimate scales 653 alerts over 22,500 blocks. Changes in failure frequency, logging templates or the share of unfamiliar workflows could alter both figures. A 20-row demonstration cannot validate this forecast.

Source — [Loghub HDFS_v1, Zenodo record 8196385](https://zenodo.org/records/8196385). See README_Part2.md for archive verification.
