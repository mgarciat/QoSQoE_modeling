# QoSQoE_modeling

[![GitHub Downloads](https://img.shields.io/github/downloads/mgarciat/QoSQoE_modeling/total?color=blue)](https://github.com/mgarciat/QoSQoE_modeling/releases)
[![GitHub Stars](https://img.shields.io/github/stars/mgarciat/QoSQoE_modeling)](https://github.com/mgarciat/QoSQoE_modeling/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/mgarciat/QoSQoE_modeling)](https://github.com/mgarciat/QoSQoE_modeling/forks)
[![GitHub Release](https://img.shields.io/github/v/release/mgarciat/QoSQoE_modeling)](https://github.com/mgarciat/QoSQoE_modeling/releases)
[![License](https://img.shields.io/github/license/mgarciat/QoSQoE_modeling)](https://github.com/mgarciat/QoSQoE_modeling)

## Overview

This repository contains the source code and datasets associated with 
the study of Quality of Service (QoS) and Quality of Experience (QoE) 
modeling for video and web-based mobile data services.

The study adopts a machine learning approach based on ordinal 
classification and feature selection to predict user-perceived service 
quality and identify the most relevant QoS factors.

## Main features

- QoS/QoE modeling for video and web-based mobile data services.
- Ordinal classification.
- Feature selection and analysis of relevant QoS factors.
- Hyperparameter tuning.
- Analysis of class imbalance.
- Interpretable machine learning.

## Repository structure

| Directory | Description |
|-----------|-------------|
| `code/` | R scripts implementing the experimental methodology. |
| `datasets/` | Datasets used in the experimental study. |

## Code

The `code` directory contains the R scripts used to conduct the 
experiments reported in the paper.

The scripts are organized according to the different experimental 
stages, including:

- Hyperparameter tuning.
- Feature selection.
- Analysis of class imbalance.
- Interpretable machine learning.

## Datasets

The `datasets` directory contains the datasets used to evaluate 
QoS/QoE models for video and web-based services, together with 
additional datasets generated during the experimental process.

## Publication and citation

If you use the source code or datasets provided in this repository, 
please cite the following paper:

García-Torres, M., Pinto-Roa, D. P., Núñez-Castillo, C., 
Quiñonez, B., Vázquez, G., Allegretti, M., & García-Diaz, M. E. (2024). 
Feature selection applied to QoS/QoE modeling on video and web-based 
mobile data services: An ordinal approach.
*Computer Communications*, 217, 230–245.

https://doi.org/10.1016/j.comcom.2024.02.004

[Read the paper (Open Access)](https://www.sciencedirect.com/science/article/pii/S0140366424000410)

### BibTeX

```bibtex
@article{garcia2024qosqoe,
    title   = {Feature selection applied to QoS/QoE modeling on
               video and web-based mobile data services: An ordinal approach},
    author  = {García-Torres, Miguel and
               Pinto-Roa, Diego P. and
               Núñez-Castillo, Carlos and
               Quiñonez, Brenda and
               Vázquez, Gabriela and
               Allegretti, Mauricio and
               García-Diaz, María E.},
    journal = {Computer Communications},
    volume  = {217},
    pages   = {230--245},
    year    = {2024},
    doi     = {10.1016/j.comcom.2024.02.004}
}
```

## Feedback and contributions

Feedback, suggestions, and contributions are welcome. Please use 
the GitHub Issues section to report problems or suggest improvements.
