"""Disease-aware therapeutic-target scoring: one model over (protein, disease) pairs.

Separate from the per-disease pipeline in downstream_tasks; it reuses that
package's labels, folds, loaders and ABMIL attention without changing them.
"""
