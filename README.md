# Visual Place Recognition


We find where a photo **(Query)** was taken by comparing it with photos of known places **(Database)**. We used ResNet18 as the backbone with three aggregators (GeM, NetVLAD and SALAD) on GSV-XS, and we test them on SF-XS, Tokyo-XS and SVOX.

This project starts from the [Visual-Place-Recognition-Project-26-27](https://github.com/FarInHeight/Visual-Place-Recognition-Project-26-27) repository.

## Results

All the results are saved in [results](./results) directory.


## Setup

We used Python 3.12 on Linux with an NVIDIA RTX 4060 Laptop GPU (8 GB).

I suggest to use **uv** as your environment manager for more information visit this [link](https://docs.astral.sh/uv/getting-started/installation/).

- Step 1: Create a virtual environment with a specific version of python
```bash
uv venv --python 3.12
```

- Step 2: activate your environment
```zsh
source .venv/bin/activate
```

- Step 3: Install the packages with their specified versions
```zsh
uv pip install -r requirements.txt
```

- Step 4: Download the datasets needed for training and testing
```bash
python download_datasets.py
```

The last command downloads the datasets into `data/`. Run all the commands from the main folder of the project.

## Files

```
.
├── adaptive                  # Extension 6.6
│   ├── check.py
│   ├── conditions.py
│   ├── final_test.py
│   ├── layer.py
│   ├── learn.py
│   ├── seed_test.py
│   ├── trained.py
│   └── train.py
|
├── compression                 # Extension 6.4
│   ├── descriptor_saver.py
│   ├── learn_pca.py
│   ├── learn_whitening.py
│   ├── smaller_descriptor.py
│   |
|   └── test_smaller.py
|
├── datasets
│   ├── __init__.py
│   ├── test_dataset.py
│   ├── train_dataset.py
│   |
|   └── transforms.py
|
├── models
│   ├── __init__.py
│   ├── netvlad.py
│   ├── resnet.py
│   └── salad.py
|
├── results
│   ├── amounts.json
│   ├── baseline_gap.json
│   ├── baseline_gem.json
│   ├── baseline_netvlad.json
│   ├── baseline_salad.json
│   ├── conditions_seed42.json
│   ├── conditions_seeds.json
│   ├── smaller_descriptors.json
│   └── smaller_validation.json
|
├── Colab_examples.ipynb
├── download_datasets.py
├── evaluation.py
├── main.py
├── parser.py
├── pyproject.toml
├── README.md
├── requirements.txt
├── training.py
└── utils.py
```

## How to reproduce the results

The seed is 42 by default. Each training saves `best.pt` (best validation R@1), `last.pt` and `training_history.json` in its folder. The folder names below are important, because the extensions use them.

### 1. Baselines

- GeM

```bash

python main.py --mode train --aggregation gem --backbone-training conv3,conv4 \
  --similarity-margin 0.9 --learning-rate 0.01 --aggregator-learning-rate 0.03 \
  --output-dir artifacts/final_gem
```

- NetVLAD

```bash

python main.py --mode train --aggregation netvlad --backbone-training conv3,conv4 \
  --similarity-margin 0.1 --learning-rate 0.001 --aggregator-learning-rate 0.003 \
  --output-dir artifacts/final_netvlad
```

- SALAD

```zsh

python main.py --mode train --aggregation salad --backbone-training conv3,conv4 \
  --similarity-margin 0.3 --learning-rate 0.0001 --aggregator-learning-rate 0.001 \
  --optimizer adamw --weight-decay 0 \
  --output-dir artifacts/final_salad
```

Test a model on all the test sets (the same for `final_netvlad` and `final_salad`). The network without fine-tuning is tested too:

```bash
python main.py --mode evaluate --checkpoint artifacts/final_gem/best.pt \
  --output-dir artifacts/final_gem
```

To continue a training that stopped, use the same command and add `--resume artifacts/final_gem/last.pt`.

### 2. Extension 6.4

- Save the descriptors 
```bash
python -m compression.descriptor_saver     
```

- PCA on training photos
```bash
python -m compression.learn_pca
```

- Whitening on Training Photos
```zsh
python -m compression.learn_whitening      
```

- Validation: Choose the method and size

```zsh
python -m compression.smaller_descriptor  
```

- Test sets
```zsh
python -m compression.test_smaller        
```


### 3. Extension 6.6

- Experiment 1: with no training:

```bash
python -m adaptive.check final_gem final_netvlad final_salad   
python -m adaptive.learn final_gem final_netvlad final_salad   
```

- Experiment 2: 
  - `plain` is the normal BN
  -  `mix` is our BN with 15 amounts
  - `mix2` has 30 amounts

```bash
python -m adaptive.train mix --mode train --aggregation salad --backbone-training conv3,conv4 \
  --similarity-margin 0.3 --learning-rate 0.0001 --aggregator-learning-rate 0.001 \
  --optimizer adamw --weight-decay 0 --seed 42 \
  --output-dir artifacts/weather_mix
```

| Version | Seed 42 | Seed 43 |
|---|---|---|
| `plain` | `artifacts/weather_plain` | `artifacts/weather_plain_43` |
| `mix` | `artifacts/weather_mix` | `artifacts/weather_mix_43` |
| `mix2` | `artifacts/weather_mix2_42` | `artifacts/weather_mix2_43` |

- Validation and test sets:

```bash
python -m adaptive.trained weather_plain weather_mix           
python -m adaptive.final_test                                 
python -m adaptive.seed_test final_salad weather_plain weather_mix weather_plain_43 \
  weather_mix_43 weather_mix2_42 weather_mix2_43               
```


## Colab

Open [`Colab_examples.ipynb`](./Colab_examples.ipynb) in Google Colab, choose a GPU in **Runtime → Change runtime type**, and run the cells in order. The trained models will be saved in your Google Drive.

