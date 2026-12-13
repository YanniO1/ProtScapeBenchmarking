"""Per-disease ABMIL on frozen ProtScape embeddings: the unit is a DRUG, its bag = the contexts of its targets.

See ``TxGNN/docs/per-disease-abmil.md`` (design, analysis rule written BEFORE any run, limitations).
No graph, no TxGNN: this package depends only on numpy, pandas, scikit-learn and torch.
"""
