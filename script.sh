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

features=(20 100 200)
vocabs=(50 100 200)
cs=(0.1 1 10)

if [[ "$method" == "cnn" ]]; then
  for dataset in "${datasets[@]}"; do
    for epoch in "${epochs[@]}"; do
      for decay in "${decays[@]}"; do
        for rate in "${learningrates[@]}"; do
          conda run -n test python cnn.py --dataset $dataset \
            --epochs $epoch \
            --weight_decay $decay \
            --learning_rate $rate \
            --batch_size 128
        done
      done
    done
  done
elif [[ "$method" == "trad" ]]; then
  for dataset in "${datasets[@]}"; do
    for feat in "${features[@]}"; do
      for vocab in "${vocabs[@]}"; do
        for c in "${cs[@]}"; do
          conda run -n test python traditional.py --dataset $dataset \
            --features $feat \
            --vocab $vocab \
            --c $c
        done
      done
    done
  done
else
  echo "Invalid method"
  exit 1
fi
