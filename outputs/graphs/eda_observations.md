# EDA observations

- The daily-mean timeline spans 2006-12-16 to 2010-11-26; visible long-term movement should be interpreted alongside the dataset's single-household scope.
- The highest mean hour is 20:00 (1.899 kWh); the lowest is 04:00 (0.444 kWh).
- The highest mean day of week is Saturday (1.247 kWh); the lowest is Thursday (0.982 kWh).
- By calendar month, the highest mean is month 12 (1.490 kWh) and the lowest is month 8 (0.574 kWh); this combines seasons across years.
- The hourly distribution has mean 1.092 kWh, median 0.803 kWh, and 95th percentile 2.865 kWh; the histogram shows the observed skew and spread.
- The correlation heatmap reports Pearson correlation for consumption and calendar indicators; these associations are descriptive and do not imply causal effects.
- The high/low-period graph ranks hour-of-day means; the top hour is 20:00 and the bottom hour is 04:00.
