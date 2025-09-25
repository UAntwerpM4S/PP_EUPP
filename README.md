# Self-attentive transformer for postprocessing ensemble weather forecasts
This is the code corresponding to the paper https://journals.ametsoc.org/view/journals/aies/4/3/AIES-D-24-0127.1.xml. The transformer described here is based on the original transformer by Finn (2021) and some parts of the code by Ashkboos et al. (2022).  The transformer presented here is designed for the fast and accurate postprocessing of ensemble weather forecasts, while allowing for a flexible inclusion of predictors and lead times. The self-attention mechanism allows for information exchange across predictor, spatial, temporal and ensemble dimension. The transformer is trained on the EUPPBenchmark dataset of Demaeyer et al. (2023) and
as a competitive benchmark, we used the classical MBM method of Van Schaeybroeck & Vannitsem (2015). 

![CRPS improvement made over the EUPPBench area when postprocessing 10m wind speed](./results/CRPS_grid_example.png)

_CRPS improvement made over the EUPPBench area when postprocessing 10m wind speed_


If you use this repository please cite:
_Van Poecke, A., Finn, T. S., Meng, R., Van den Bergh, J., Smet, G., Demaeyer, J., ... & Hellinckx, P. (2025). Self-attentive Transformer for fast and accurate postprocessing of temperature and wind speed forecasts. Artificial Intelligence for the Earth Systems, 4(3), 240127._
### Structure
The scripts here work with relative directories. 
```
PP_EUPP/
├── ClassicalMBM
│   └── trainMBM.py #Script to train the classical MBM methods 
├── data #training data should be downloaded here 
│   └── Download_EUPPBench.py #Script to download the EUPPBench data. 
├── LICENSE
├── Loader.py #data loader script, extracts data and prepares it for training
├── README.md
├── results
│   ├── CRPS_grid_example.png
│   └── Transformerweights #store the weights of your trained transformer here 
├── Train.py script that executed the training. 
├── TrainValTestSplit #scripts used to split the data into training, validation and testing sets. 
│   ├── splitdates.py
│   ├── test_era5_files.pkl
│   ├── test_eupp_files.pkl
│   ├── train_era5_files.pkl
│   ├── train_eupp_files.pkl
│   ├── val_era5_files.pkl
│   └── val_eupp_files.pkl
├── Transformer.py #The actual transformer. For more details on this architecture, check the paper. 
└── utils
    ├── __init__.py
    ├── metrics.py #CPRS and truncated CRPS are defiend here. 
    └── parser.py
```

You can specify most parameters in the command line, e.g. an example training command would be; 
```
python3 Train.py --loss CRPS --ens-num 11 --target-var t2m --lr 0.001 --epochs 50 --batch-size 2 --nheads 8 --num_blocks 4 --projection_channels 64 --mlp_mult 4 --num_predictors=12
``` 

#### References
 * https://arxiv.org/abs/2106.13924
 * https://proceedings.neurips.cc/paper_files/paper/2022/hash/89e44582fd28ddfea1ea4dcb0ebbf4b0-Abstract-Datasets_and_Benchmarks.html.
 * https://essd.copernicus.org/articles/15/2635/2023/essd-15-2635-2023.html
 * https://rmets.onlinelibrary.wiley.com/doi/full/10.1002/qj.2397

