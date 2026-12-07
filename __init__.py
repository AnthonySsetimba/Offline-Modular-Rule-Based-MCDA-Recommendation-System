"""Modular rule-based MCDA recommendation pipeline (Karamoja case study).

Modules follow Chapter 3, Section 3.3:
    intake      M1  validation, defaults, flags
    rules       M2  Layer 1: hard rules R1-R3
    bwm         --  Best-Worst Method weight elicitation and aggregation
    scoring     M3  Layer 2: normalisation and weighted additive score
    allocation  M4  Layer 3: greedy allocation + linear-programming benchmark
    explain     M5  explanation output
    checks      M6  computational checks (C1-C6, C8)
"""
CRITERIA = ["proximity", "urgency", "shelf_life_slack", "recipient_size"]
EPS = 1e-9
