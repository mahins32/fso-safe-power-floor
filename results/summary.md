Share of samples below the floor, 20 ms ahead, linear forecaster. The promise is 5%.

| Tested on | Trained on | fixed | rescaled once | learned | learned, scaled | adaptive | fixed, online | adaptive, online |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 m | same link | 8.1% | 5.0% | 7.0% | 5.2% | 5.4% | 5.0% | 5.0% |
| 42 m | other sites | 0.0% | 0.4% | 2.3% | 3.9% | 3.6% | 5.0% | 5.0% |
| 42 m | matched simulation | 3.9% | 5.0% | 3.9% | 5.3% | 5.3% | 5.0% | 5.0% |
| 42 m | random simulation | 0.0% | 0.1% | 3.9% | 4.8% | 4.7% | 5.0% | 5.0% |
| 500 m night | same link | 4.1% | 4.3% | 4.3% | 5.3% | 5.3% | 5.0% | 5.0% |
| 500 m night | other sites | 0.0% | 2.6% | 7.3% | 5.5% | 5.5% | 4.9% | 5.0% |
| 500 m night | matched simulation | 4.0% | 4.9% | 4.0% | 5.7% | 5.6% | 5.0% | 5.0% |
| 500 m night | random simulation | 0.0% | 0.3% | 4.9% | 5.6% | 6.2% | 4.9% | 5.0% |
| 500 m day | same link | 11.9% | 9.4% | 9.7% | 4.6% | 4.8% | 5.2% | 5.0% |
| 500 m day | other sites | 0.6% | 7.7% | 1.2% | 5.3% | 5.7% | 5.0% | 5.0% |
| 500 m day | matched simulation | 10.2% | 11.0% | 10.2% | 5.4% | 5.6% | 5.2% | 5.0% |
| 500 m day | random simulation | 7.7% | 2.0% | 5.9% | 6.1% | 7.0% | 5.1% | 5.1% |
| chamber fan | same link | 5.5% | 8.2% | 5.4% | 4.9% | 5.2% | 5.0% | 5.0% |
| chamber fan | other sites | 0.0% | 0.6% | 0.1% | 4.3% | 4.4% | 4.9% | 5.0% |
| chamber fan | matched simulation | 18.7% | 19.7% | 16.3% | 13.3% | 15.6% | 5.1% | 5.1% |
| chamber fan | random simulation | 0.0% | 0.4% | 2.8% | 4.6% | 5.1% | 4.8% | 5.0% |
| chamber heat | same link | 5.8% | 7.8% | 5.7% | 5.0% | 5.2% | 5.0% | 5.0% |
| chamber heat | other sites | 34.3% | 5.1% | 25.0% | 7.7% | 8.2% | 5.6% | 5.0% |
| chamber heat | matched simulation | 20.6% | 16.7% | 19.7% | 9.1% | 9.9% | 5.1% | 5.0% |
| chamber heat | random simulation | 22.8% | 3.9% | 9.7% | 8.1% | 8.8% | 5.2% | 5.0% |
| chamber mixed A | same link | 2.6% | 2.8% | 2.4% | 5.1% | 4.9% | 4.9% | 5.0% |
| chamber mixed A | other sites | 21.8% | 1.0% | 14.4% | 6.4% | 7.2% | 5.0% | 5.0% |
| chamber mixed A | matched simulation | 5.6% | 4.8% | 5.8% | 8.3% | 7.9% | 4.9% | 5.0% |
| chamber mixed A | random simulation | 12.1% | 0.7% | 7.4% | 6.8% | 8.0% | 4.9% | 5.0% |
| chamber mixed B | same link | 1.2% | 1.2% | 1.1% | 5.5% | 6.9% | 4.9% | 5.1% |
| chamber mixed B | other sites | 18.9% | 0.3% | 9.6% | 6.5% | 8.9% | 5.2% | 5.1% |
| chamber mixed B | matched simulation | 1.5% | 1.4% | 1.4% | 6.6% | 8.2% | 4.9% | 5.1% |
| chamber mixed B | random simulation | 7.3% | 0.2% | 7.1% | 7.0% | 10.2% | 5.0% | 5.1% |

All cases and horizons.

| Method | Lowest | Highest | Mean distance from 5% | Worst minute | Worst share while rough | Quantile loss, relative to fixed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.0% | 34.3% | 6.4 points | 36% | 35% | 1.00 |
| rescaled once | 0.1% | 19.7% | 3.4 points | 22% | 24% | 0.74 |
| learned | 0.1% | 25.0% | 3.8 points | 27% | 30% | 0.64 |
| learned, scaled | 2.8% | 13.3% | 1.5 points | 14% | 12% | 0.54 |
| adaptive | 2.6% | 15.6% | 2.1 points | 16% | 14% | 0.56 |
| fixed, online | 4.8% | 5.6% | 0.1 points | 10% | 14% | 0.57 |
| adaptive, online | 5.0% | 5.2% | 0.0 points | 5% | 4% | 0.56 |
