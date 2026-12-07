#!/bin/bash

if [[ -z $1 ]]; then
  echo "pass a method (trad | cnn)"
  exit 1
else
  method=$1
fi

datasets=("cifar10" "imagenette")
epochs=(30 50 70)
decays=(1e-2 1e-3 1e-4)
learningrates=(1e-3 1e-4 1e-5)

if [[ "$method" == "cnn" ]]; then
  for dataset in "${datasets[@]}"; do
    for epoch in "${epochs[@]}"; do
      for decay in "${decays[@]}"; do
        for rate in "${learningrates[@]}"; do
          conda run -n test python cnn.py --dataset $dataset \
            --epochs $epoch \
            --weight_decay $decay \
            --learning_rate $rate
        done
      done
    done
  done
else
  echo "Invalid method"
  exit 1
fi
