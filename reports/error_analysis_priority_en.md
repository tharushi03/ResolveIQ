# Error analysis - priority (en)

- Train / test: 18921 / 4741
- Classes: 3
- Macro-F1: 0.6675  Accuracy: 0.6745

## Per class

| label   |   precision |   recall |     f1 |   support |
|:--------|------------:|---------:|-------:|----------:|
| high    |      0.6945 |   0.7105 | 0.7024 |      1779 |
| low     |      0.6157 |   0.6338 | 0.6246 |      1024 |
| medium  |      0.6883 |   0.6631 | 0.6754 |      1938 |

## Ordinal error (priority is ordered, so distance matters)

```json
{
  "mean_absolute_error": 0.3904,
  "off_by_one": 0.2605,
  "off_by_two_or_more": 0.065,
  "over_estimated": 773,
  "under_estimated": 770
}
```

## Worst confusions

| true   | pred   |   count |
|:-------|:-------|--------:|
| medium | high   |     398 |
| high   | medium |     365 |
| medium | low    |     255 |
| low    | medium |     217 |
| low    | high   |     158 |
| high   | low    |     150 |

## Example mistakes

- **true:** high | **predicted:** low
  > Feature Query Dear Customer Support,\n\nI hope this message reaches you in good health. I am eager to learn more about the features of one of your products. Would you be able to share comprehensive details about its func

- **true:** medium | **predicted:** high
  > Connectivity Problems with Printer on MacBook Pro Dear Support Team,\n\nI am reporting a recurring issue with the Laser Printer when printing from MacBook Pros running macOS 15. Several team members have recently encount

- **true:** high | **predicted:** medium
  > Proposal for Upgrades to Big Data Analytics Systems Dear Customer Support Team,\n\nI hope this message reaches you well. I am writing to request improvements to our existing big data analytics infrastructure. Our goal is
