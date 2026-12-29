# Wing_Pattern_Segmentation

# Lepidoptera specimen and wing segmentation

This repository contains two U-Net models with a ResNet34 backbone for segmenting images of Lepidoptera specimens. Images were trained on speciemns from the genus *Zygaena*. The first is a **binary model** that segments the entire specimen from the background. The second is a **multi-class model** that segments the wing pattern, distinguishing the spots from the rest of the wing (wing background) on both the forewings and hindwings.

![Alt Text](images/figure2.png)


## Models
| Model | Classes | Output |
|---|---|---|
| Binary | 2 | Background, specimen |
| Multi-class | 5 | Background, forewing spot, forewing background, hindwing spot, hindwing background |


## Dataset
A total of 600 images were manually annotated and split 80:20 into training (480 images) and validation (120 images) sets. Data augmentation was applied to the training images only, expanding the training set to 1,440 images.

## Data preparation
The original images ranged from 2604 × 2508 to 5472 × 3648 pixels. The network input size was 256 × 256 pixels, and three strategies were used:

| Resized to | Patches of 256 × 256 |
|---|---|
| 256 × 256 | 1 (no patching) |
| 512 × 512 | 4 |
| 768 × 768 | 9 |

Patches were created with the `patchify` Python package (v0.2.3). Predicted patches can be reassembled into higher-resolution masks, which helps preserve morphological detail.

## Training
| Setting | Value |
|---|---|
| Encoder weights | ImageNet |
| Activation | Sigmoid |
| Loss | Binary cross-entropy |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch sizes tested | 16, 32, 64, 128 |
| Epochs tested | 60, 80, 100 |

## Repository structure
```
├── binary/        # training code, model weights
├── multiclass/    # training code, model weights
└── requirements.txt
```

## Cite our work
If you use our script, model or refer to this work please use the following citation:

Author: 
Sneha Bhansali, Dr. Marianne Espeland Dr. Christoph Mayer\
Leibniz Institute for the Analysis of Biodiversity Change (LIB), Bonn, Germany


```
@Article{,
  title = ,
  author = ,
  journal = ,
  volume = ,
  year = ,
  doi = ,
  url = ,
}
```

## Question
In case of questions not answered here or would like to get in touch, please contact! 
