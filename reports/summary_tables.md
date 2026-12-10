# HAM10000 Experiment Summary Tables

## 1. Main Comparison & Ablations (Test Set, 0% Synthetic Missing Metadata)

| run_name | config_stem | arch | loss | modality_dropout_p | use_reliability_gate | seed | val_macro_f1 | test_macro_f1 | test_bal_acc | test_mal_recall | test_acc | test_auroc | test_ece | params | latency_ms | peak_vram_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a1_no_moddrop_s42 | a1_no_moddrop | reliability_gated | logit_adjusted_focal | 0.0000 | True | 42 | 0.7858 | 0.7144 | 0.7589 | 0.7070 | 0.8310 | 0.9620 | 0.0722 | 28245422 | 6.4780 | 133.5200 |
| a2_ce_loss_s42 | a2_ce_loss | reliability_gated | ce | 0.3000 | True | 42 | 0.7893 | 0.7142 | 0.7010 | 0.6883 | 0.8451 | 0.9637 | 0.1395 | 28245422 | 6.5090 | 133.5200 |
| a3_no_gate_s42 | a3_no_gate | reliability_gated | logit_adjusted_focal | 0.3000 | False | 42 | 0.7808 | 0.7295 | 0.7677 | 0.7201 | 0.8458 | 0.9740 | 0.0962 | 27936686 | 6.2210 | 132.3400 |
| b1_convnext_ce_s123 | b1_convnext_ce | image_only | ce | 0.0000 | False | 123 | 0.7921 | 0.7174 | 0.6973 | 0.6889 | 0.8498 | 0.9656 | 0.1304 | 27825511 | 6.0670 | 131.9200 |
| b1_convnext_ce_s2026 | b1_convnext_ce | image_only | ce | 0.0000 | False | 2026 | 0.7771 | 0.7344 | 0.7293 | 0.6956 | 0.8519 | 0.9673 | 0.1318 | 27825511 | 6.1350 | 131.9200 |
| b1_convnext_ce_s42 | b1_convnext_ce | image_only | ce | 0.0000 | False | 42 | 0.7812 | 0.7352 | 0.7113 | 0.6785 | 0.8444 | 0.9645 | 0.1384 | 27825511 | 6.0760 | 131.9200 |
| b2_convnext_la_focal_s123 | b2_convnext_la_focal | image_only | logit_adjusted_focal | 0.0000 | False | 123 | 0.7620 | 0.7573 | 0.8050 | 0.7554 | 0.8532 | 0.9670 | 0.0887 | 27825511 | 6.7370 | 131.9200 |
| b2_convnext_la_focal_s2026 | b2_convnext_la_focal | image_only | logit_adjusted_focal | 0.0000 | False | 2026 | 0.7447 | 0.7058 | 0.7321 | 0.6506 | 0.8330 | 0.9534 | 0.0819 | 27825511 | 6.7170 | 131.9200 |
| b2_convnext_la_focal_s42 | b2_convnext_la_focal | image_only | logit_adjusted_focal | 0.0000 | False | 42 | 0.7941 | 0.7587 | 0.7767 | 0.7299 | 0.8438 | 0.9602 | 0.0908 | 27825511 | 6.3400 | 131.9200 |
| b3_naive_concat_s123 | b3_naive_concat | naive_concat | logit_adjusted_focal | 0.0000 | False | 123 | 0.7750 | 0.7181 | 0.7536 | 0.7468 | 0.8485 | 0.9625 | 0.0816 | 27831719 | 6.1350 | 131.9400 |
| b3_naive_concat_s2026 | b3_naive_concat | naive_concat | logit_adjusted_focal | 0.0000 | False | 2026 | 0.7651 | 0.7436 | 0.7818 | 0.7483 | 0.8411 | 0.9691 | 0.0886 | 27831719 | 6.3380 | 131.9400 |
| b3_naive_concat_s42 | b3_naive_concat | naive_concat | logit_adjusted_focal | 0.0000 | False | 42 | 0.7837 | 0.7088 | 0.7393 | 0.7239 | 0.8330 | 0.9688 | 0.1058 | 27831719 | 6.2220 | 131.9400 |
| p1_proposed_rgf_s123 | p1_proposed_rgf | reliability_gated | logit_adjusted_focal | 0.3000 | True | 123 | 0.7801 | 0.7155 | 0.7391 | 0.6675 | 0.8492 | 0.9713 | 0.0930 | 28245422 | 6.6840 | 133.5200 |
| p1_proposed_rgf_s2026 | p1_proposed_rgf | reliability_gated | logit_adjusted_focal | 0.3000 | True | 2026 | 0.7818 | 0.7149 | 0.7479 | 0.7162 | 0.8350 | 0.9534 | 0.0997 | 28245422 | 6.5670 | 133.5200 |
| p1_proposed_rgf_s42 | p1_proposed_rgf | reliability_gated | logit_adjusted_focal | 0.3000 | True | 42 | 0.7880 | 0.7226 | 0.7459 | 0.7086 | 0.8343 | 0.9629 | 0.1100 | 28245422 | 6.4120 | 133.5200 |
| p2_dug_cpf_s123 | p2_dug_cpf | decoupled_ugf | logit_adjusted_focal | 0.3000 | True | 123 | 0.7782 | 0.7127 | 0.7666 | 0.7325 | 0.8323 | 0.9501 | 0.0855 | 27827700 | 6.8810 | 131.9300 |
| p2_dug_cpf_s2026 | p2_dug_cpf | decoupled_ugf | logit_adjusted_focal | 0.3000 | True | 2026 | 0.7846 | 0.7293 | 0.7759 | 0.7421 | 0.8364 | 0.9547 | 0.0965 | 27827700 | 6.5260 | 131.9300 |
| p2_dug_cpf_s42 | p2_dug_cpf | decoupled_ugf | logit_adjusted_focal | 0.3000 | True | 42 | 0.7677 | 0.7386 | 0.7792 | 0.7279 | 0.8384 | 0.9670 | 0.1017 | 27827700 | 6.8480 | 131.9300 |


## 2. Missing-Metadata Stress Test (Test Set)

| run_name | config_stem | arch | seed | f1_m000 | f1_m025 | f1_m050 | f1_m100 | f1_drop_0_to_100 | mal_rec_m000 | mal_rec_m100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a1_no_moddrop_s42 | a1_no_moddrop | reliability_gated | 42 | 0.7144 | 0.7149 | 0.7089 | 0.7068 | 0.0076 | 0.7070 | 0.6697 |
| a2_ce_loss_s42 | a2_ce_loss | reliability_gated | 42 | 0.7142 | 0.7122 | 0.7087 | 0.7072 | 0.0069 | 0.6883 | 0.6692 |
| a3_no_gate_s42 | a3_no_gate | reliability_gated | 42 | 0.7295 | 0.7339 | 0.7315 | 0.7261 | 0.0034 | 0.7201 | 0.7180 |
| b1_convnext_ce_s123 | b1_convnext_ce | image_only | 123 | 0.7174 | 0.7174 | 0.7174 | 0.7174 | 0.0000 | 0.6889 | 0.6889 |
| b1_convnext_ce_s2026 | b1_convnext_ce | image_only | 2026 | 0.7344 | 0.7344 | 0.7344 | 0.7344 | 0.0000 | 0.6956 | 0.6956 |
| b1_convnext_ce_s42 | b1_convnext_ce | image_only | 42 | 0.7352 | 0.7352 | 0.7352 | 0.7352 | 0.0000 | 0.6785 | 0.6785 |
| b2_convnext_la_focal_s123 | b2_convnext_la_focal | image_only | 123 | 0.7573 | 0.7573 | 0.7573 | 0.7573 | 0.0000 | 0.7554 | 0.7554 |
| b2_convnext_la_focal_s2026 | b2_convnext_la_focal | image_only | 2026 | 0.7058 | 0.7058 | 0.7058 | 0.7058 | 0.0000 | 0.6506 | 0.6506 |
| b2_convnext_la_focal_s42 | b2_convnext_la_focal | image_only | 42 | 0.7587 | 0.7587 | 0.7587 | 0.7587 | 0.0000 | 0.7299 | 0.7299 |
| b3_naive_concat_s123 | b3_naive_concat | naive_concat | 123 | 0.7181 | 0.7118 | 0.7101 | 0.6999 | 0.0182 | 0.7468 | 0.7009 |
| b3_naive_concat_s2026 | b3_naive_concat | naive_concat | 2026 | 0.7436 | 0.7438 | 0.7424 | 0.7354 | 0.0082 | 0.7483 | 0.7300 |
| b3_naive_concat_s42 | b3_naive_concat | naive_concat | 42 | 0.7088 | 0.7119 | 0.7118 | 0.7044 | 0.0043 | 0.7239 | 0.7199 |
| p1_proposed_rgf_s123 | p1_proposed_rgf | reliability_gated | 123 | 0.7155 | 0.7173 | 0.7181 | 0.7190 | -0.0035 | 0.6675 | 0.6740 |
| p1_proposed_rgf_s2026 | p1_proposed_rgf | reliability_gated | 2026 | 0.7149 | 0.7148 | 0.7096 | 0.6992 | 0.0157 | 0.7162 | 0.6974 |
| p1_proposed_rgf_s42 | p1_proposed_rgf | reliability_gated | 42 | 0.7226 | 0.7236 | 0.7217 | 0.7133 | 0.0093 | 0.7086 | 0.6942 |
| p2_dug_cpf_s123 | p2_dug_cpf | decoupled_ugf | 123 | 0.7127 | 0.7144 | 0.7120 | 0.7201 | -0.0074 | 0.7325 | 0.7201 |
| p2_dug_cpf_s2026 | p2_dug_cpf | decoupled_ugf | 2026 | 0.7293 | 0.7330 | 0.7352 | 0.7329 | -0.0036 | 0.7421 | 0.7276 |
| p2_dug_cpf_s42 | p2_dug_cpf | decoupled_ugf | 42 | 0.7386 | 0.7429 | 0.7388 | 0.7232 | 0.0153 | 0.7279 | 0.7218 |


## 3. Multi-Seed Variability (Mean / Std across Seeds)

| config_stem | n_seeds | macro_f1_mean | macro_f1_std | bal_acc_mean | bal_acc_std | mal_recall_mean | mal_recall_std | f1_m100_mean | f1_m100_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1_convnext_ce | 3 | 0.7290 | 0.0101 | 0.7127 | 0.0160 | 0.6876 | 0.0086 | 0.7290 | 0.0101 |
| b2_convnext_la_focal | 3 | 0.7406 | 0.0301 | 0.7713 | 0.0367 | 0.7120 | 0.0546 | 0.7406 | 0.0301 |
| b3_naive_concat | 3 | 0.7235 | 0.0180 | 0.7582 | 0.0217 | 0.7397 | 0.0136 | 0.7132 | 0.0193 |
| p1_proposed_rgf | 3 | 0.7177 | 0.0043 | 0.7443 | 0.0046 | 0.6974 | 0.0262 | 0.7105 | 0.0102 |
| p2_dug_cpf | 3 | 0.7269 | 0.0131 | 0.7739 | 0.0065 | 0.7342 | 0.0073 | 0.7254 | 0.0067 |

