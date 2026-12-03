"""Production observation pipelines (fail-closed, no parameter search).

Modules here run *fixed, versioned* configurations to produce auditable
observation reports.  They never tune parameters, train models, consume
holdout, promote champions, touch accounts or place orders.
"""
