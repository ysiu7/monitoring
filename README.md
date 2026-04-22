# ML Fleet Monitor

Dashboard do monitorowania wielu modeli naraz: binary classification i uplift modelling.

Projekt rozdziela monitoring na dwie warstwy:

1. **Input-time / scoring-time** — metryki znane w chwili wyznaczania predykcji.
2. **Outcome-time** — metryki liczone tylko dla rekordów, dla których wynik jest już znany po domknięciu okna obserwacji.

To ważne szczególnie dla uplift modelling, gdzie po wdrożeniu polityki progowej nie obserwujesz już kontrfaktycznych rezultatów dla całej populacji.

---

## Co monitoruje dashboard

### 1. Metryki input-time

To są metryki dostępne natychmiast, bez czekania na target:

- drift cech,
- drift score / uplift score,
- rozkład score,
- udział rekordów powyżej progu decyzyjnego,
- liczba rekomendowanych akcji,
- missingness,
- wolumen danych.

Dla uplift dodatkowo w tej warstwie nie używa się już klasycznych KPI opartych o pełne porównanie treatment vs control jako bieżącego online monitoring.

### 2. Metryki outcome-time

To są metryki liczone po zamknięciu okna obserwacji, tylko na rekordach z `outcome_observed = 1`:

- dla binary: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, ROC, PR curve,
- dla uplift: observed outcome rate, realized treatment rate, observed outcome w kohortach policyjnych, wynik po decylach score.

---

## Dlaczego uplift jest traktowany inaczej

Po wdrożeniu polityki typu „treat jeśli uplift score >= próg” przestajesz widzieć pełny kontrfaktyczny świat.

W praktyce oznacza to, że:
- sukcesy treatment poniżej progu nie są już obserwowane,
- sukcesy control powyżej progu też nie są w pełni widoczne,
- klasyczne metryki typu ATE, Qini, Uplift@K i CR treat/control przestają być poprawnym bieżącym monitoringiem online.

Dlatego w tym projekcie:
- takie metryki nie są pokazywane jako główne KPI online,
- pozostają ewentualnie jako analiza offline lub benchmark historyczny,
- bieżący monitoring bazuje na metrykach obserwowalnych i driftowych.

---

## Evidently

Projekt maksymalnie wykorzystuje Evidently do części input-time, czyli do:

- driftu cech,
- driftu score,
- monitoringu rozkładów,
- porównania reference vs current.

Warstwa outcome-time pozostaje częściowo custom, bo dla uplift trzeba ją liczyć dopiero po domknięciu okna obserwacji i tylko na danych, dla których target faktycznie jest już dostępny.

---

## Struktura plików

- `app.py` — główny dashboard Dash.
- `monitor.py` — logika monitoringu i agregacji metryk.
- `config.py` — rejestr modeli i ścieżek do danych.
- `detail.py` — widok modeli binary.
- `uplift.py` — widok modeli uplift.
- `fleet.py` — widok listy wszystkich modeli.
- `theme.py` — paleta kolorów i styl wykresów.
- `generate_sample_data.py` — generowanie przykładowych danych.
- `README.md` — ten plik.

---

## Wymagane kolumny

### Binary classification

Minimalnie:
- `target`
- `prediction`
- `score`
- cechy wymienione w `features`

Opcjonalnie:
- `outcome_observed` — jeśli część rekordów ma jeszcze niezamknięte okno obserwacji.

### Uplift

Minimalnie:
- `treatment`
- `outcome`
- `uplift_score`
- cechy wymienione w `features`

Opcjonalnie:
- `outcome_observed` — przydatne, jeśli część zdarzeń jeszcze nie jest znana.

---

## Konfiguracja modelu

Przykład wpisu:

```python
"Promo Uplift": {
    "task": "uplift",
    "reference_path": DATA_DIR / "uplift_reference.parquet",
    "current_path": DATA_DIR / "uplift_current.parquet",
    "features": ["age", "tenure", "spend_30d", "logins_7d", "segment"],
    "treatment_col": "treatment",
    "outcome_col": "outcome",
    "uplift_score_col": "uplift_score",
    "decision_threshold": 0.50,
    "outcome_observed_col": "outcome_observed",
    "description": "Targetowanie kampanii promocyjnej — ranking upliftowy",
    "owner": "Zespół Marketing",
    "thresholds": {
        "observed_outcome_min": 0.10,
    },
}
```

---

## Uruchomienie

1. Zainstaluj zależności.
2. Wygeneruj sample data:
   ```bash
   python generate_sample_data.py
   ```
3. Uruchom dashboard:
   ```bash
   python app.py
   ```

Następnie otwórz aplikację lokalnie w przeglądarce.

---

## Jak interpretować uplift po wdrożeniu

Jeśli model uplift decyduje o ekspozycji na treatment na podstawie progu, to monitoring powinien odpowiadać na dwa różne pytania:

- Czy model nadal **rankuje** populację sensownie?
- Czy po czasie **realizuje się** oczekiwany efekt biznesowy?

Pierwsze pytanie odpowiada warstwa input-time.  
Drugie pytanie odpowiada warstwa outcome-time.

---

## Uwaga praktyczna

Jeśli chcesz dodać nowy model, najlepiej od razu zadbaj o:
- kolumnę `outcome_observed`,
- jasną definicję okna obserwacji,
- próg decyzyjny dla modelu,
- rozdzielenie danych reference i current.

To pozwala monitorować model bez mieszania informacji, które są dostępne od razu, z tymi, które pojawiają się dopiero później.