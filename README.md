# How many flights does this engine have left?

Remaining-useful-life prediction for turbofan engines on NASA's C-MAPSS FD002 data (six operating
conditions, one fault mode), with a Streamlit dashboard. Course project for
Intelligent Data Systems.

## Results

| Model | Evaluated on | RMSE (cycles) | MAE (cycles) |
|---|---|---:|---:|
| CNN-LSTM with attention | **official test set, 259 engines** | **16.6** | **12.8** |
| CNN-LSTM with attention | engines held out from training | 17.0 | 13.4 |
| Random forest | random 20% of rows | 21.0 | 16.0 |
| Linear regression | random 20% of rows | 22.2 | 17.9 |

The rows are not a fair race. The two classical models were scored on random rows, so cycles of the
same engine sit on both sides of their split, which flatters them. The CNN-LSTM never saw its test
engines, and it still has the lowest error. Its NASA score on the official test set, which punishes
late predictions more than early ones, is 1,512.

## How it works

1. The target is the number of cycles left, capped at 130, because a healthy engine shows no wear.
2. Seven sensors that barely move are dropped.
3. K-means finds the six operating conditions, and each sensor is normalised within its condition.
   Without this step the flight regime hides the wear.
4. Rolling means and deviations over 5 cycles are added.
5. The network reads the sequence with a convolution, a bidirectional LSTM and attention over time.
   Its validation split is by engine.

## Run it

```bash
pip install streamlit tensorflow scikit-learn pandas numpy matplotlib seaborn
streamlit run app.py            # uses the trained model in this repository
python supervised_models.py     # trains all three models again
```

The dashboard has four tabs: data exploration, model training, clustering (K-means against Ward), and
prediction for an uploaded file. An upload needs C-MAPSS layout: 26 space-separated columns, no
header (engine, cycle, 3 settings, 21 sensors).

Data: [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
