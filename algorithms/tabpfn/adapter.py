"""Adapter SynthBridge per TabPFN (generazione sintetica via TabPFNUnsupervisedModel)."""

import inspect
import os

# Consente l'esecuzione su CPU anche oltre il limite di sicurezza (1000 righe per v2)
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import numpy as np
import pandas as pd


def supported_kwargs(cls, kwargs: dict) -> dict:
    """Filtra solo i parametri supportati dalla versione installata di tabpfn."""
    accepted = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kwargs.items() if k in accepted}


def build_estimator(cls, version: str, common_kw: dict):
    """Istanzia TabPFNClassifier o TabPFNRegressor nella versione richiesta."""
    if version == "v2":
        try:
            from tabpfn.constants import ModelVersion
            if hasattr(cls, "create_default_for_version"):
                return cls.create_default_for_version(
                    ModelVersion.V2,
                    **supported_kwargs(cls, common_kw),
                )
        except Exception as exc:
            print(f"[avviso] fallback al costruttore standard ({exc})", flush=True)
    return cls(**supported_kwargs(cls, common_kw))


def generate(data: pd.DataFrame, n_rows: int, params: dict, info: dict) -> pd.DataFrame:
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

    seed = info.get("seed", 42)
    max_ctx = int(params["max_context_rows"])

    # 1. Eventuale sottocampionamento del contesto su dataset molto grandi
    if len(data) > max_ctx:
        print(f"[info] dataset ridotto da {len(data)} a {max_ctx} righe di contesto", flush=True)
        work_df = data.sample(n=max_ctx, random_state=seed).reset_index(drop=True)
    else:
        work_df = data.copy()

    cat_cols = set(info["categorical_columns"])
    int_cols = set(info["integer_columns"])

    # 2. Separazione colonne costanti/tutte-NA e codifica in tensore float32 (preservando i NaN)
    active_cols = []
    constant_vals = {}
    cat_maps = {}
    encoded_cols = []
    cat_indices = []

    for col in data.columns:
        non_na = work_df[col].dropna()
        if len(non_na) == 0:
            constant_vals[col] = pd.NA
            continue
        if non_na.nunique() <= 1:
            constant_vals[col] = non_na.iloc[0]
            continue

        idx = len(active_cols)
        active_cols.append(col)

        if col in cat_cols:
            cats = pd.Categorical(work_df[col])
            cat_maps[col] = list(cats.categories)
            codes = cats.codes.astype("float32")
            codes[codes == -1] = np.nan
            encoded_cols.append(codes)
            cat_indices.append(idx)
        else:
            encoded_cols.append(pd.to_numeric(work_df[col], errors="coerce").to_numpy(dtype="float32"))

    if not active_cols:
        return pd.DataFrame({c: [constant_vals[c]] * n_rows for c in data.columns})

    X_np = np.column_stack(encoded_cols)
    X_tensor = torch.tensor(X_np, dtype=torch.float32)

    # 3. Selezione dispositivo (CPU di default, oppure auto: cuda -> mps -> cpu)
    device = params["device"]
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    common_kw = dict(
        n_estimators=int(params["n_estimators"]),
        device=device,
        random_state=seed,
        ignore_pretraining_limits=True,
        memory_saving_mode=True,
    )

    version = params["model_version"]
    info["progress"](0.15, f"caricamento TabPFN ({version}, {device})")
    clf = build_estimator(TabPFNClassifier, version, common_kw)
    reg = build_estimator(TabPFNRegressor, version, common_kw)

    model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)
    model.set_categorical_features(cat_indices)
    
    try:
      model.fit(X_tensor)
      # 4. Campionamento sintetico colonna per colonna
      info["progress"](0.35, f"campionamento ({params['n_permutations']} perm., t={params['temperature']})")
      synth_tensor = model.generate_synthetic_data(
          n_samples=int(n_rows),
          t=float(params["temperature"]),
          n_permutations=int(params["n_permutations"]),
      )
      synth_np = synth_tensor.detach().cpu().numpy()
    except (MemoryError, RuntimeError) as exc:
      msg = str(exc).lower()
      if isinstance(exc, MemoryError) or "out of memory" in msg or "alloc" in msg:
        raise RuntimeError(
          f"Memoria esaurita (OOM) su {X_tensor.shape[0]} righe x {X_tensor.shape[1]} colonne"
          f"(device={device}). Riduci 'max_context_rows' o 'n_estimators'."
        ) from exc
      raise
    # 5. Decodifica e ripristino tipi/ordine colonne
    info["progress"](0.9, "decodifica colonne")
    out = pd.DataFrame(index=range(n_rows))
    used_cat_indices = set(getattr(model, "categorical_features", None) or [])

    for idx, col in enumerate(active_cols):
        vals = synth_np[:, idx]
        if col in cat_maps:
            cats = cat_maps[col]
            is_nan = np.isnan(vals)
            clipped = np.clip(np.round(np.nan_to_num(vals, nan=0.0)).astype(int), 0, len(cats) - 1)
            decoded = np.array([cats[k] for k in clipped], dtype=object)
            decoded[is_nan] = None
            out[col] = decoded
        else:
            # Se TabPFN ha trattato una colonna numerica discreta come categorica (indici 0..K-1),
            # rimappa gli indici sui valori unici ordinati della colonna originale.
            if idx in used_cat_indices:
                orig_vals = np.sort(pd.to_numeric(work_df[col], errors="coerce").dropna().unique())
                if len(orig_vals) > 0:
                    is_nan = np.isnan(vals)
                    clipped = np.clip(np.round(np.nan_to_num(vals, nan=0.0)).astype(int), 0, len(orig_vals) - 1)
                    vals = orig_vals[clipped].astype("float64")
                    vals[is_nan] = np.nan

            if col in int_cols:
                out[col] = pd.Series(vals).round().astype("Int64")
            else:
                out[col] = vals.astype("float64")

    for col, val in constant_vals.items():
        out[col] = val

    return out[list(data.columns)]
