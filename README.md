# YEG-Waste-Sorter
Take a photo or ask a question, and find out which cart an item goes in.

## Who it's for
It's for anyone unfamiliar with the sorting rules in the city ( e.g International students, new Immigrants )

## The problem
Most of the people especially in a city like Edmonton full of people from different cultures faces a problem understanding the waste sorting rules of the city affecting later on the way of getting rid of them causing pollution and even higher cost and maintenance.

## What counts as a right answer
1. It names the right cart.
2. It links to the city rule it used.
3. It says "not sure" when no rule covers the item.

## Photo classifier results
**Model kept:** `baseline`, because it had the best validation macro F1: 0.889, ahead of `lower-lr` (0.874) and `frozen` (0.83). See the [MLflow comparison](reports/mlflow_comparison.png).

Test accuracy: 0.86 | Macro F1: 0.87 (baseline model, 713 test photos)

The model most often confuses metal and plastic: it labelled 10 metal items as plastic and 10 plastic items as metal ([confusion matrix](reports/baseline_confusion.png)). This is probably because both are often shiny, crumpled packaging with printed labels, so they can look alike in a photo.

Photos: [RealWaste dataset](https://archive.ics.uci.edu/dataset/908/realwaste), licensed under CC BY 4.0.

## Status
In progress.

## Please note
This is an unofficial student project. It is not run or approved by the City of Edmonton.
Always check edmonton.ca for the current rules.