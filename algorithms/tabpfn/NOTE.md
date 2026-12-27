# TabPFN (Unsupervised) — Note implementative

## Scelte implementative
- **API utilizzata:** `TabPFNUnsupervisedModel` da `tabpfn-extensions`, che combina `TabPFNClassifier` e `TabPFNRegressor` per fattorizzare e campionare la distribuzione congiunta colonna per colonna.
- **Checkpoint di default (`v2`):** corrisponde al modello descritto in Hollmann et al. (*Nature*, 2025) con pesi aperti scaricati automaticamente alla prima esecuzione; è comunque esposto il parametro `model_version` (`v2` / `auto`).
- **Pre- e post-processing:** le colonne categoriche vengono codificate temporaneamente in indici numerici preservando i `NaN` (gestiti nativamente da TabPFN); eventuali colonne costanti o interamente `NA` vengono isolate e reinserite in output. Le colonne intere vengono arrotondate e le variabili numeriche a bassa cardinalità eventualmente trattate come categoriche dal modello vengono rimappate sui valori reali originali.
- **Default adatti a CPU:** `n_estimators = 2`, `n_permutations = 1`, `max_context_rows = 1000`, `device = cpu`, con `TABPFN_ALLOW_CPU_LARGE_DATASET=true` e `memory_saving_mode=True` per evitare blocchi o OOM su macchine senza GPU.

## Limiti noti
- Nel paper di riferimento TabPFN v2 è validato fino a **10.000 righe**, **500 feature** e **10 classi** per variabile categorica; la complessità cresce quadraticamente con righe e colonne ($O(n^2 + m^2)$).
- La generazione è sequenziale sulle colonne e ripetuta per ogni permutazione: su CPU i tempi crescono sensibilmente aumentando numero di feature, `n_permutations` o `n_estimators`.
- Al primo avvio è necessaria connessione Internet per scaricare in cache i pesi pre-addestrati (~73 MB complessivi).

## Tempi di esecuzione osservati (CPU, parametri di default)
- `iris` (150 × 5 → 150 righe): **~8.1 s** (dopo il download iniziale dei pesi)
- `mtcars` (32 × 11 → 100 righe): **~10.9 s**
- `airquality` (153 × 6 con NA → 150 righe): **~10.1 s**