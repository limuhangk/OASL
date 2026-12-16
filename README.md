# OASL

Occurrence-Aware Shapelet Learning for Multivariate Time Series Classification


Multivariate time series classification (MTSC) supports activity recognition and physiological monitoring in Web-connected sensing services, where predictions benefit from interpretable temporal evidence. Shapelet-based methods provide local subsequence evidence but typically summarize sliding-window matches through a single extremal score, discarding temporal occurrence information. We propose Occurrence-Aware Shapelet Learning (OASL), which combines matching strength and occurrence pattern as complementary classification evidence.
OASL complements strongest-match predictions with a residual correction learned from matching-response trajectories, while retaining additive shapelet--channel contributions in the strength branch.
Confidence-gated fusion further combines the occurrence-augmented shapelet path with a raw-series expert. Experiments on 30 UEA datasets and two clinical datasets, MIMIC-III and PTB-XL, show that OASL achieves state-of-the-art average accuracy, with ablations supporting the complementary value of matching strength and temporal occurrence patterns.
