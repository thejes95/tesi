import numpy as np

counts = np.loadtxt(
    "matrix_correlation/correlation_counts.csv",
    delimiter=",",
    skiprows=1,
    dtype=np.int64
)

print("Minimo numero di eventi:", counts.min())
print("Massimo numero di eventi:", counts.max())

print("Coppie con meno di 100 eventi:",
      np.sum(counts < 100))

print("Coppie con meno di 1000 eventi:",
      np.sum(counts < 1000))
