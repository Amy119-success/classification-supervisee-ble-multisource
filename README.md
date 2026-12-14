# Classification supervisée des types et des variétés de blé à partir de données multisources (N'Diol et Fanaye)

Ce dépôt contient les scripts Python de modélisation et d'évaluation pour la classification supervisée du blé irrigué sur les sites de **N'Diol** et **Fanaye** (campagne 2025–2026).

## Tâches de classification
1. **Classification binaire (`02_classification_binaire.py`) :** distinction entre **blé dur** (*Amina*, *Fanaye* — 348 observations) et **blé tendre** (*Alioune*, *Hamat* — 340 observations).
2. **Classification multi-classes (`03_classification_multiclasse.py`) :** discrimination des **quatre variétés** (*Amina*, *Fanaye*, *Alioune*, *Hamat* — 170 à 174 observations par classe).

## Exécution sur Google Colab

```python
!git clone https://github.com
%cd NOM_DE_TON_DEPOT
!pip install -q -r requirements.txt

# Importer le fichier base_ble.csv dans le dossier data/ puis exécuter :
!python 02_classification_binaire.py
!python 03_classification_multiclasse.py
```
