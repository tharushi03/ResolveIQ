# Error analysis - priority (de)

- Train / test: 23839 / 5864
- Classes: 5
- Macro-F1: 0.7568  Accuracy: 0.6895

## Per class

| label    |   precision |   recall |     f1 |   support |
|:---------|------------:|---------:|-------:|----------:|
| critical |      0.8051 |   0.9666 | 0.8785 |       359 |
| high     |      0.6501 |   0.6641 | 0.657  |      1846 |
| low      |      0.6393 |   0.611  | 0.6248 |      1198 |
| medium   |      0.6845 |   0.6594 | 0.6717 |      2096 |
| very_low |      0.9295 |   0.9753 | 0.9519 |       365 |

## Ordinal error (priority is ordered, so distance matters)

```json
{
  "mean_absolute_error": 0.3712,
  "off_by_one": 0.2505,
  "off_by_two_or_more": 0.06,
  "over_estimated": 1002,
  "under_estimated": 819
}
```

## Worst confusions

| true     | pred     |   count |
|:---------|:---------|--------:|
| medium   | high     |     464 |
| high     | medium   |     376 |
| low      | medium   |     260 |
| medium   | low      |     246 |
| low      | high     |     185 |
| high     | low      |     159 |
| high     | critical |      83 |
| low      | very_low |      21 |
| critical | high     |      11 |
| very_low | low      |       8 |
| medium   | very_low |       3 |
| high     | very_low |       2 |
| critical | very_low |       1 |
| very_low | medium   |       1 |
| medium   | critical |       1 |

## Example mistakes

- **true:** high | **predicted:** low
  > Anfrage zur Klärung der Auswirkungen eines Serviceausfalls Sehr geehrtes Kundendienstteam,\n\nich hoffe, diese Nachricht erreicht Sie wohlbehalten. Ich schreibe, um eine Klärung bezüglich des kürzlichen Ausfalls Ihres Di

- **true:** low | **predicted:** medium
  > Anfrage zu Sicherheitsvorkehrungen Sehr geehrter Kundendienst,\n\nich bitte um umfassende Details zu den Sicherheitsmaßnahmen bei EMR/PACS-Integrationen mit IoT-Medizinprodukten. Besonders wichtig sind mir die Einhaltung

- **true:** medium | **predicted:** high
  > Multiple Device Connectivity Issues Following Recent OS Update Dear Support Team,\n\nI wish to report several connectivity disruptions encountered recently with multiple devices connected to my system. The affected hardw

- **true:** medium | **predicted:** high
  > System outages affecting EMR Telemedicine services Dear Customer Support Team,\n\nI wish to report a critical incident impacting several desktop application devices within our facility. Widespread system failures have oc

- **true:** medium | **predicted:** high
  > Update der Systemkonfiguration Sehr geehrter Kundendienst,\n\nich bitte um Anpassungen an den IT-Einstellungen für mehrere Geräte, inklusive MacBook Air, Drucker und Smart Hub Switch. Ziel ist es, die Sicherheitsstandard

- **true:** high | **predicted:** medium
  > Guidelines for Product Returns Dear Customer Support Team,\n\nI hope this message finds you well. I am reaching out to request a comprehensive guide on the return procedure for a recent purchase. I want to ensure I follo
