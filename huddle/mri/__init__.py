"""The hospital (MRI suite): clear a patient for an MRI scan.

Robots navigate six rooms and inspect documents and equipment, with move budgets and access rules. The data is the
hospital's export: ``environment`` reads it and applies moves, ``difficulty`` holds the easy setting's changes,
``generate`` runs Open Deliberation, ``protocol`` runs Huddle (``huddle_once``), ``evaluate`` scores.
"""
