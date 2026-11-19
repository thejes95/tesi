
import ROOT
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import os
from glob import glob

# ==========================================
# 1. CONFIGURAZIONE
# ==========================================

ROOT.gROOT.SetBatch(True)

BKG_DIR = "/mnt/bidone/data_jessica_merged"
TREE_NAME = "Events"

OUTPUT_DIR = "matrix_correlation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 100000

# True = prova sui primi 100000 eventi
# False = analisi completa
TEST_MODE = False
TEST_EVENTS = 100000

# ==========================================
# 2. CARICAMENTO DEI FILE ROOT
# ==========================================

files = sorted(glob(os.path.join(BKG_DIR, "*.root")))

chain = ROOT.TChain(TREE_NAME)

for filename in files:
    if chain.Add(filename) == 0:
        raise RuntimeError(
            f"Impossibile aggiungere: {filename}"
        )

n_total = chain.GetEntries()

if TEST_MODE:
    n_to_process = min(TEST_EVENTS, n_total)
else:
    n_to_process = n_total

print("Eventi nel TChain:", n_total, flush=True)
print("Eventi da elaborare:", n_to_process, flush=True)

# ==========================================
# 3. DEFINIZIONE DELLE 56 VARIABILI
# ==========================================

particles = {
    "Jet": 10,
    "Muon": 4,
    "Ele": 4
}

features = ["pt", "eta", "phi"]

variables = []

for particle, nmax in particles.items():
    for i in range(nmax):
        for feature in features:
            variables.append(
                f"{particle}{i+1}_{feature}"
            )

variables += ["MET_pt", "MET_phi"]

n_vars = len(variables)

assert n_vars == 56

print("Numero variabili:", n_vars, flush=True)

# ==========================================
# 4. MATRICI PER IL CALCOLO DI PEARSON
# ==========================================

shape = (n_vars, n_vars)

counts = np.zeros(shape, dtype=np.int64)

sum_x = np.zeros(shape, dtype=np.float64)
sum_x2 = np.zeros(shape, dtype=np.float64)
sum_xy = np.zeros(shape, dtype=np.float64)

# ==========================================
# 5. LETTURA DI UN SINGOLO EVENTO
# ==========================================

def read_event(tree):

    event = np.full(
        n_vars,
        np.nan,
        dtype=np.float64
    )

    col = 0

    for particle, nmax in particles.items():

        pt = getattr(tree, f"{particle}_pt")
        eta = getattr(tree, f"{particle}_eta")
        phi = getattr(tree, f"{particle}_phi")

        # Verifica che i vettori siano coerenti
        if not (len(pt) == len(eta) == len(phi)):
            raise ValueError(
                f"Dimensioni incoerenti per {particle}"
            )

        n_present = min(len(pt), nmax)

        for i in range(n_present):

            event[col] = pt[i]
            event[col + 1] = eta[i]
            event[col + 2] = phi[i]

            col += 3

        # Salta le posizioni delle
        # particelle mancanti.
        col += 3 * (nmax - n_present)

    event[54] = tree.ScoutingMET_pt
    event[55] = tree.ScoutingMET_phi

    return event

# ==========================================
# 6. AGGIORNAMENTO DELLE STATISTICHE
# ==========================================

def process_chunk(data):

    global counts, sum_x, sum_x2, sum_xy

    valid = np.isfinite(data)

    # Matrice 0/1 per i valori presenti.
    mask = valid.astype(np.float64)

    # Le posizioni mancanti diventano zero
    # soltanto durante i calcoli.
    x = np.where(valid, data, 0.0)

    # Numero di eventi validi per coppia.
    counts += (
        valid.astype(np.int64).T
        @ valid.astype(np.int64)
    )

    # Somme dei valori per coppia.
    sum_x += x.T @ mask

    # Somme dei quadrati per coppia.
    sum_x2 += (x * x).T @ mask

    # Somme dei prodotti.
    sum_xy += x.T @ x

# ==========================================
# 7. LETTURA SEQUENZIALE DEL TTREE
# ==========================================

print("\nInizio lettura sequenziale...", flush=True)

buffer = np.full(
    (CHUNK_SIZE, n_vars),
    np.nan,
    dtype=np.float64
)

buffer_count = 0
total_events = 0

for entry in range(n_to_process):

    bytes_read = chain.GetEntry(entry)

    if bytes_read <= 0:
        raise RuntimeError(
            f"Errore di lettura all'evento {entry}"
        )

    buffer[buffer_count] = read_event(chain)

    buffer_count += 1
    total_events += 1

    # Quando il buffer è pieno,
    # aggiorniamo le statistiche.
    if buffer_count == CHUNK_SIZE:

        process_chunk(buffer)

        buffer_count = 0

        print(
            f"Eventi elaborati: "
            f"{total_events}/{n_to_process}",
            flush=True
        )

# Elabora anche l'ultimo blocco
# eventualmente incompleto.
if buffer_count > 0:

    process_chunk(buffer[:buffer_count])

    print(
        f"Eventi elaborati: "
        f"{total_events}/{n_to_process}",
        flush=True
    )

print("\nLettura completata!", flush=True)

# ==========================================
# 8. CORRELAZIONE DI PEARSON
# ==========================================

n = counts.astype(np.float64)

with np.errstate(
    divide="ignore",
    invalid="ignore"
):

    covariance_num = (
        sum_xy - (sum_x * sum_x.T) / n
    )

    var_x = (
        sum_x2 - (sum_x * sum_x) / n
    )

    var_y = var_x.T

    denominator = np.sqrt(
        np.maximum(var_x, 0.0)
        * np.maximum(var_y, 0.0)
    )

    corr = np.full(shape, np.nan)

    valid_corr = (
        (counts >= 2)
        & (var_x > 0)
        & (var_y > 0)
        & (denominator > 0)
    )

    corr[valid_corr] = (
        covariance_num[valid_corr]
        / denominator[valid_corr]
    )

# Controllo numerico prima di limitare
# gli eventuali arrotondamenti.
finite = np.isfinite(corr)

if np.any(np.abs(corr[finite]) > 1.000001):
    print(
        "ATTENZIONE: correlazioni fuori "
        "dall'intervallo fisico [-1, 1]"
    )

corr = np.clip(corr, -1, 1)

# Simmetria numerica
corr = (corr + corr.T) / 2

# ==========================================
# 9. SALVATAGGIO CSV
# ==========================================

np.savetxt(
    os.path.join(
        OUTPUT_DIR, "correlation_matrix.csv"
    ),
    corr,
    delimiter=",",
    header=",".join(variables),
    comments=""
)

np.savetxt(
    os.path.join(
        OUTPUT_DIR, "correlation_counts.csv"
    ),
    counts,
    delimiter=",",
    fmt="%d",
    header=",".join(variables),
    comments=""
)

with open(
    os.path.join(OUTPUT_DIR, "variables.txt"),
    "w"
) as f:

    for i, name in enumerate(variables):
        f.write(f"{i}: {name}\n")

# ==========================================
# 10. HEATMAP
# ==========================================

fig, ax = plt.subplots(figsize=(18, 16))

im = ax.imshow(
    corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    interpolation="nearest"
)

ax.set_xticks(np.arange(n_vars))
ax.set_yticks(np.arange(n_vars))

ax.set_xticklabels(
    variables,
    rotation=90,
    fontsize=6
)

ax.set_yticklabels(
    variables,
    fontsize=6
)

cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.035,
    pad=0.02
)

cbar.set_label(
    "Pearson correlation coefficient"
)

ax.set_title(
    "CMS Scouting Background - Correlation Matrix"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "correlation_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 11. CONTROLLI FINALI
# ==========================================

print("\n========== CONTROLLI ==========")

print("Eventi elaborati:", total_events)
print("Dimensione matrice:", corr.shape)

print(
    "Matrice simmetrica:",
    np.allclose(
        corr, corr.T, equal_nan=True
    )
)

print(
    "Numero NaN:",
    np.isnan(corr).sum()
)

print(
    "Jet1_pt - Jet2_pt:",
    corr[0, 3]
)

print(
    "Jet1_pt - MET_pt:",
    corr[0, 54]
)

print(
    "Diagonale:",
    np.diag(corr)
)

print("Analisi terminata!")


